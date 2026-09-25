"""
Safe, Tenant-Isolated Entity Resolution and Canonicalization Policy.

Design Principles:
1. Canonicalize only unambiguous differences: case-folding, whitespace normalization,
   and standard trailing punctuation / known safe domain aliases.
2. Keep surface aliases and provenance records separate from the canonical entity.
3. Strict non-merging guard: NEVER automatically merge people, organizations, systems,
   or concepts solely because their names are similar (e.g. edit distance or embedding similarity).
4. Strict tenant isolation: all alias registries, lookup tables, and canonical mappings
   are strictly partitioned by tenant_id.
"""

import re
from typing import Dict, List, Optional, Set, Tuple


# Known safe business / entity suffix expansions (unambiguous)
SAFE_SUFFIX_EXPANSIONS = {
    r"\binc\.?$": "Inc",
    r"\bcorp\.?$": "Corp",
    r"\bllc\.?$": "LLC",
    r"\bltd\.?$": "Ltd",
    r"\bco\.?$": "Co",
}

# Known safe acronym normalizations
SAFE_ACRONYMS = {
    "u.s.a.": "USA",
    "u.s.": "US",
    "u.k.": "UK",
    "e.u.": "EU",
    "a.i.": "AI",
    "m.l.": "ML",
    "k.g.": "KG",
}


def normalize_whitespace(text: str) -> str:
    """Collapses consecutive whitespace characters into a single space and strips ends."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def strip_edge_punctuation(text: str) -> str:
    """Strips leading/trailing quotation marks, asterisks, brackets, and periods."""
    if not text:
        return ""
    cleaned = text.strip(" \t\n\r\"'`*()[]{}<>.,;:")
    return cleaned


def canonicalize_entity_name(name: str, entity_type: Optional[str] = None) -> Tuple[str, str]:
    """
    Deterministically canonicalizes an entity name.
    
    Returns:
        (display_name, canonical_key)
        - display_name: Clean, readable presentation name (e.g. 'Jane Thorne', 'Zenith Nexus Corp')
        - canonical_key: Normalized lowercase comparison key (e.g. 'jane thorne', 'zenith nexus corp')
    """
    if not name or not isinstance(name, str):
        return "", ""

    # 1. Clean whitespace & outer punctuation
    cleaned = normalize_whitespace(strip_edge_punctuation(name))
    if not cleaned:
        return "", ""

    # 2. Check acronym replacements
    lowered = cleaned.lower()
    if lowered in SAFE_ACRONYMS:
        cleaned = SAFE_ACRONYMS[lowered]
        canonical_key = cleaned.lower()
        return cleaned, canonical_key

    # 3. Canonical key is lowercase normalized
    canonical_key = cleaned.lower()

    return cleaned, canonical_key


class SafeEntityResolver:
    """
    Tenant-partitioned entity resolution registry.
    Preserves alias provenance without dangerous fuzzy auto-merging.
    """

    def __init__(self):
        # tenant_id -> {alias_key: (canonical_name, canonical_key)}
        self._tenant_aliases: Dict[str, Dict[str, Tuple[str, str]]] = {}
        # tenant_id -> {canonical_key: Set[alias_surface_forms]}
        self._tenant_known_entities: Dict[str, Dict[str, Set[str]]] = {}

    def register_safe_alias(
        self,
        tenant_id: str,
        canonical_name: str,
        alias_name: str,
    ) -> None:
        """
        Registers an explicit, verified alias for a canonical entity within a tenant partition.
        """
        if not tenant_id or not canonical_name or not alias_name:
            return

        c_disp, c_key = canonicalize_entity_name(canonical_name)
        a_disp, a_key = canonicalize_entity_name(alias_name)

        if not c_key or not a_key:
            return

        if tenant_id not in self._tenant_aliases:
            self._tenant_aliases[tenant_id] = {}
        if tenant_id not in self._tenant_known_entities:
            self._tenant_known_entities[tenant_id] = {}

        # Register alias mapping
        self._tenant_aliases[tenant_id][a_key] = (c_disp, c_key)

        # Track alias on canonical entity
        if c_key not in self._tenant_known_entities[tenant_id]:
            self._tenant_known_entities[tenant_id][c_key] = set()
        self._tenant_known_entities[tenant_id][c_key].add(a_disp)

    def resolve(
        self,
        tenant_id: str,
        name: str,
        entity_type: Optional[str] = None,
    ) -> Tuple[str, str, bool]:
        """
        Resolves an entity name within the tenant's partition.
        
        Returns:
            (canonical_name, canonical_key, was_alias_resolved)
        """
        if not tenant_id or not name:
            return "", "", False

        disp_name, c_key = canonicalize_entity_name(name, entity_type=entity_type)
        if not c_key:
            return "", "", False

        tenant_map = self._tenant_aliases.get(tenant_id, {})
        if c_key in tenant_map:
            canon_disp, canon_key = tenant_map[c_key]
            return canon_disp, canon_key, True

        # Register this canonical entity if not known
        if tenant_id not in self._tenant_known_entities:
            self._tenant_known_entities[tenant_id] = {}
        if c_key not in self._tenant_known_entities[tenant_id]:
            self._tenant_known_entities[tenant_id][c_key] = set()
        self._tenant_known_entities[tenant_id][c_key].add(disp_name)

        return disp_name, c_key, False

    def get_known_aliases(self, tenant_id: str, canonical_key: str) -> List[str]:
        """Returns all recorded surface aliases for a canonical entity key within a tenant."""
        return list(self._tenant_known_entities.get(tenant_id, {}).get(canonical_key.lower(), set()))

    def check_safe_non_merge_policy(
        self,
        entity_a: str,
        type_a: str,
        entity_b: str,
        type_b: str,
    ) -> bool:
        """
        Enforces policy: two entities with different canonical keys or different types
        must NEVER be automatically merged, even if Levenshtein distance is small.
        Returns True if entities are legally distinct (safe non-merge).
        """
        _, key_a = canonicalize_entity_name(entity_a)
        _, key_b = canonicalize_entity_name(entity_b)

        # Different canonical keys -> distinct entities
        if key_a != key_b:
            return True

        # Same string but different non-empty types -> distinct entities (e.g. Apple Organization vs Apple Concept)
        if type_a and type_b and type_a.upper() != type_b.upper():
            return True

        return False


# Module-level default resolver
_GLOBAL_RESOLVER = SafeEntityResolver()


def get_entity_resolver() -> SafeEntityResolver:
    """Returns the shared entity resolver instance."""
    return _GLOBAL_RESOLVER
