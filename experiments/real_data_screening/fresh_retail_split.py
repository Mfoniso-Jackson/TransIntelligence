"""Which stores of FreshRetailNet-LT may be looked at before the next experiment is designed.

Fixed before any value was read. A store is `screening` (about 10%), `development` (about 30%) or `held out` (the rest), by a hash of its
id, so that whole stores are kept apart. Only `screening` stores were opened for docs/milestone11.
"""
import hashlib


def part_of(store_id: int) -> str:
    share = int(hashlib.sha256(f"milestone11/{int(store_id)}".encode()).hexdigest(), 16) % 1000
    return "screening" if share < 100 else "development" if share < 400 else "held out"
