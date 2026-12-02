"""Download Pokémon card metadata and images for local indexing.

Primary source: PokemonTCG/pokemon-tcg-data on GitHub.
Automatic fallback: TCGdex API (api.tcgdex.net) if a set or image asset is
unavailable in pokemon-tcg-data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
from typing import Any, Optional

from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

POKEMON_TCG_DATA_BASE = (
    "https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master"
)
TCGDEX_API_BASE = "https://api.tcgdex.net/v2/en"

DEFAULT_SETS = ["surging sparks", "ascended heroes"]
DEFAULT_DATA_DIR = Path("data")


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "pokevision/0.1"})
    return session


def _match_set(sets_list: list[dict[str, Any]], query: str) -> Optional[dict[str, Any]]:
    q_raw = query.strip().lower()
    q_norm = _normalize_text(query)

    # 1. Exact ID or PTCGO code match
    for s in sets_list:
        set_id = str(s.get("id", "")).lower()
        ptcgo = str(s.get("ptcgoCode", "")).lower()
        if q_raw and (q_raw == set_id or (ptcgo and q_raw == ptcgo)):
            return s

    # 2. Exact normalized name match
    for s in sets_list:
        if _normalize_text(str(s.get("name", ""))) == q_norm:
            return s

    # 3. Substring match on normalized name
    for s in sets_list:
        if q_norm and q_norm in _normalize_text(str(s.get("name", ""))):
            return s

    return None


def _fetch_from_pokemon_tcg_data(
    session: requests.Session,
    set_query: str,
    image_quality: str = "large",
) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Try resolving and fetching a set from PokemonTCG/pokemon-tcg-data."""
    sets_resp = session.get(f"{POKEMON_TCG_DATA_BASE}/sets/en.json", timeout=20)
    sets_resp.raise_for_status()
    sets_list = sets_resp.json()

    matched_set = _match_set(sets_list, set_query)
    if not matched_set:
        return None

    set_id = matched_set["id"]
    cards_resp = session.get(
        f"{POKEMON_TCG_DATA_BASE}/cards/en/{set_id}.json", timeout=30
    )
    if cards_resp.status_code == 404:
        return None
    cards_resp.raise_for_status()
    raw_cards = cards_resp.json()

    set_info = {
        "id": set_id,
        "name": matched_set.get("name", set_id),
        "series": matched_set.get("series", ""),
        "ptcgo_code": matched_set.get("ptcgoCode", ""),
        "release_date": matched_set.get("releaseDate", ""),
        "total": matched_set.get("total", len(raw_cards)),
        "source": "pokemon-tcg-data",
    }

    normalized_cards: list[dict[str, Any]] = []
    for card in raw_cards:
        images = card.get("images") or {}
        primary_url = images.get(image_quality) or images.get("large") or images.get("small")
        fallback_url = images.get("small") if primary_url != images.get("small") else None
        normalized_cards.append(
            {
                "id": card["id"],
                "name": card.get("name", ""),
                "set_id": set_id,
                "set_name": set_info["name"],
                "number": str(card.get("number", "")),
                "rarity": card.get("rarity", ""),
                "supertype": card.get("supertype", ""),
                "subtypes": card.get("subtypes", []),
                "hp": card.get("hp", ""),
                "types": card.get("types", []),
                "artist": card.get("artist", ""),
                "image_url": primary_url,
                "fallback_image_url": fallback_url,
                "source": "pokemon-tcg-data",
            }
        )
    return set_info, normalized_cards


def _fetch_tcgdex_card_detail(
    session: requests.Session, card_id: str
) -> dict[str, Any]:
    resp = session.get(f"{TCGDEX_API_BASE}/cards/{card_id}", timeout=15)
    resp.raise_for_status()
    return resp.json()


def _fetch_from_tcgdex(
    session: requests.Session,
    set_query: str,
    image_quality: str = "large",
    max_workers: int = 8,
) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Fallback: resolve and fetch a set from TCGdex REST API."""
    sets_resp = session.get(f"{TCGDEX_API_BASE}/sets", timeout=20)
    sets_resp.raise_for_status()
    sets_list = sets_resp.json()

    matched_set = _match_set(sets_list, set_query)
    if not matched_set:
        return None

    set_id = matched_set["id"]
    set_resp = session.get(f"{TCGDEX_API_BASE}/sets/{set_id}", timeout=20)
    set_resp.raise_for_status()
    set_payload = set_resp.json()

    brief_cards = set_payload.get("cards", [])
    details_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_tcgdex_card_detail, session, c["id"]): c["id"]
            for c in brief_cards
        }
        for future in as_completed(futures):
            cid = futures[future]
            try:
                details_by_id[cid] = future.result()
            except Exception:
                details_by_id[cid] = {}

    quality_tag = "high" if image_quality == "large" else "low"
    set_info = {
        "id": set_id,
        "name": set_payload.get("name", matched_set.get("name", set_id)),
        "series": (set_payload.get("serie") or {}).get("name", ""),
        "ptcgo_code": "",
        "release_date": set_payload.get("releaseDate", ""),
        "total": (set_payload.get("cardCount") or {}).get("total", len(brief_cards)),
        "source": "tcgdex",
    }

    normalized_cards: list[dict[str, Any]] = []
    for brief in brief_cards:
        cid = brief["id"]
        detail = details_by_id.get(cid, {})
        base_img = detail.get("image") or brief.get("image")
        primary_url = f"{base_img}/{quality_tag}.png" if base_img else None
        fallback_url = f"{base_img}/low.png" if base_img and quality_tag == "high" else None
        stage = detail.get("stage")
        normalized_cards.append(
            {
                "id": cid,
                "name": detail.get("name") or brief.get("name", ""),
                "set_id": set_id,
                "set_name": set_info["name"],
                "number": str(detail.get("localId") or brief.get("localId", "")),
                "rarity": detail.get("rarity", ""),
                "supertype": detail.get("category", ""),
                "subtypes": [stage] if stage else [],
                "hp": str(detail["hp"]) if detail.get("hp") is not None else "",
                "types": detail.get("types", []),
                "artist": detail.get("illustrator", ""),
                "image_url": primary_url,
                "fallback_image_url": fallback_url,
                "source": "tcgdex",
            }
        )
    return set_info, normalized_cards


def _download_single_image(
    session: requests.Session,
    card: dict[str, Any],
    images_dir: Path,
    force: bool = False,
) -> tuple[dict[str, Any], bool, str]:
    """Download and verify one card image as PNG/JPG."""
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", card["id"])
    dest_path = images_dir / f"{safe_id}.png"

    if dest_path.exists() and not force:
        updated = dict(card)
        updated["image_path"] = dest_path.as_posix()
        return updated, True, "cached"

    urls = [u for u in (card.get("image_url"), card.get("fallback_image_url")) if u]
    last_err = "no image URL"
    for url in urls:
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_suffix(".tmp")
            tmp_path.write_bytes(resp.content)
            # Verify readable image and convert to standard RGB PNG if needed
            with Image.open(tmp_path) as img:
                img.convert("RGB").save(dest_path, format="PNG")
            tmp_path.unlink(missing_ok=True)
            updated = dict(card)
            updated["image_path"] = dest_path.as_posix()
            return updated, True, "downloaded"
        except Exception as exc:
            last_err = str(exc)

    return card, False, last_err


def _download_set_cards(
    session: requests.Session,
    set_info: dict[str, Any],
    cards: list[dict[str, Any]],
    images_root: Path,
    max_workers: int,
    force: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Download all card images for a single resolved set."""
    set_id = set_info["id"]
    set_images_dir = images_root / set_id
    set_images_dir.mkdir(parents=True, exist_ok=True)

    downloaded_cards: list[dict[str, Any]] = []
    failed = 0
    cached = 0
    new_downloads = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _download_single_image, session, card, set_images_dir, force
            )
            for card in cards
        ]
        for idx, future in enumerate(as_completed(futures), start=1):
            card_record, ok, status = future.result()
            if ok:
                downloaded_cards.append(card_record)
                if status == "cached":
                    cached += 1
                else:
                    new_downloads += 1
            else:
                failed += 1
                if failed <= 5:
                    print(f"[data] WARN: failed {card_record['id']}: {status}")

            if idx % 50 == 0 or idx == len(cards):
                print(
                    f"[data]   {set_id}: {idx}/{len(cards)} processed "
                    f"(downloaded={new_downloads}, cached={cached}, failed={failed})"
                )

    return downloaded_cards, failed


def download_sets(
    set_queries: list[str],
    data_dir: Path = DEFAULT_DATA_DIR,
    image_quality: str = "large",
    max_workers: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch metadata and images for the given sets and rebuild data/catalog.json."""
    sets_dir = data_dir / "sets"
    images_root = data_dir / "images"
    sets_dir.mkdir(parents=True, exist_ok=True)
    images_root.mkdir(parents=True, exist_ok=True)

    session = _create_session()
    all_catalog_cards: list[dict[str, Any]] = []

    for query in set_queries:
        print(f"\n[data] Resolving set: '{query}'...")
        resolved = _fetch_from_pokemon_tcg_data(
            session, query, image_quality=image_quality
        )
        if resolved is None:
            print(
                f"[data] '{query}' not found in pokemon-tcg-data; falling back to TCGdex..."
            )
            resolved = _fetch_from_tcgdex(
                session,
                query,
                image_quality=image_quality,
                max_workers=max_workers,
            )

        if resolved is None:
            raise ValueError(
                f"Could not find set matching '{query}' in pokemon-tcg-data or TCGdex."
            )

        set_info, cards = resolved
        print(
            f"[data] Found '{set_info['name']}' (id={set_info['id']}, "
            f"cards={len(cards)}, source={set_info['source']})"
        )
        downloaded_cards, failed = _download_set_cards(
            session, set_info, cards, images_root, max_workers, force
        )

        # If upstream pokemon-tcg-data image CDN is unreachable, retry via TCGdex
        if not downloaded_cards and set_info["source"] == "pokemon-tcg-data":
            print(
                f"[data] All image downloads failed from pokemon-tcg-data ({failed} failed); "
                "retrying via TCGdex..."
            )
            tcgdex_resolved = _fetch_from_tcgdex(
                session,
                query,
                image_quality=image_quality,
                max_workers=max_workers,
            )
            if tcgdex_resolved is not None:
                set_info, cards = tcgdex_resolved
                print(
                    f"[data] Found '{set_info['name']}' (id={set_info['id']}, "
                    f"cards={len(cards)}, source={set_info['source']})"
                )
                downloaded_cards, _ = _download_set_cards(
                    session, set_info, cards, images_root, max_workers, force
                )

        # Sort deterministically by card number then id
        downloaded_cards.sort(key=lambda c: (c.get("number", ""), c.get("id", "")))

        set_id = set_info["id"]
        set_json_path = sets_dir / f"{set_id}.json"
        set_json_path.write_text(
            json.dumps({"set": set_info, "cards": downloaded_cards}, indent=2),
            encoding="utf-8",
        )
        all_catalog_cards.extend(downloaded_cards)

    # Merge with any previously downloaded sets in data/sets/ so catalog stays complete
    merged_by_id: dict[str, dict[str, Any]] = {}
    for set_file in sorted(sets_dir.glob("*.json")):
        payload = json.loads(set_file.read_text(encoding="utf-8"))
        for card in payload.get("cards", []):
            if card.get("image_path") and Path(card["image_path"]).exists():
                merged_by_id[card["id"]] = card

    catalog = sorted(
        merged_by_id.values(),
        key=lambda c: (c.get("set_id", ""), c.get("number", ""), c.get("id", "")),
    )
    catalog_path = data_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"\n[data] Saved unified catalog with {len(catalog)} cards -> {catalog_path}")
    return catalog


def list_available_sets(source: str = "pokemon-tcg-data") -> None:
    """Print available English sets from the selected upstream source."""
    session = _create_session()
    if source == "tcgdex":
        resp = session.get(f"{TCGDEX_API_BASE}/sets", timeout=20)
    else:
        resp = session.get(f"{POKEMON_TCG_DATA_BASE}/sets/en.json", timeout=20)
    resp.raise_for_status()
    sets_list = resp.json()
    for s in sets_list:
        print(f"{s.get('id', ''):12s} | {s.get('name', '')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Pokémon TCG card metadata and images."
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=DEFAULT_SETS,
        help='Set names or IDs to download (default: "surging sparks" "ascended heroes").',
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Root directory for downloaded sets, images, and catalog (default: data).",
    )
    parser.add_argument(
        "--quality",
        choices=["large", "small"],
        default="large",
        help="Image quality preference (default: large).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent download workers (default: 8).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download images even if already cached locally.",
    )
    parser.add_argument(
        "--list-sets",
        choices=["pokemon-tcg-data", "tcgdex"],
        default=None,
        help="List available English sets from an upstream source and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_sets:
        list_available_sets(args.list_sets)
        return
    download_sets(
        set_queries=args.sets,
        data_dir=args.data_dir,
        image_quality=args.quality,
        max_workers=args.workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
