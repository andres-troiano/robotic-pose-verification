"""The explicit scope of a reconstruction and the categories it covers.

A plan is chosen by name and never inferred from folders or keys. Its categories are
fixed by its scope, so a partial, mixed or reordered plan cannot be built. Omitting
the plan always means development only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
    ViewSpec,
    parse_view_key,
)
from pose_verification.datasets.robi_layout import ROBI_LAYOUTS, TRANSFER_LAYOUTS

DEVELOPMENT_CATEGORIES = tuple(CATEGORIES)
RESERVED_CATEGORIES = tuple(TRANSFER_LAYOUTS)
TRANSFER = "transfer"
SYNTHETIC_TRANSFER = "synthetic_transfer"
SCOPE_CATEGORIES = {
    "development": DEVELOPMENT_CATEGORIES,
    "synthetic": DEVELOPMENT_CATEGORIES,
    # Generated files only. It exercises the seven-category path and qualifies no real run.
    SYNTHETIC_TRANSFER: tuple(ROBI_LAYOUTS),
    # Naming this scope opens nothing. Every reader of its files needs verified inputs.
    TRANSFER: tuple(ROBI_LAYOUTS),
}


class ScopeError(ValueError):
    """Raised when a reconstruction request is outside the allowed scope."""


@dataclass(frozen=True)
class CategoryPlan:
    scope: str
    categories: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.scope not in SCOPE_CATEGORIES:
            raise ScopeError(f"unsupported reconstruction scope: {self.scope}")
        if self.categories != SCOPE_CATEGORIES[self.scope]:
            raise ScopeError(
                f"{self.scope} scope requires exactly these categories in order: "
                f"{', '.join(SCOPE_CATEGORIES[self.scope])}"
            )

    @property
    def reserved(self) -> tuple[str, ...]:
        return tuple(name for name in self.categories if name in RESERVED_CATEGORIES)

    @property
    def reserved_scenes(self) -> list[tuple[str, int]]:
        """Planned reserved scenes in fold order, whether or not they were listed."""

        return [(category, scene) for category in self.reserved for scene in PILOT_SCENES]

    def require_category(self, category: str) -> str:
        if category in self.categories:
            return category
        if category in RESERVED_CATEGORIES:
            raise ScopeError(f"reserved category is outside this reconstruction: {category}")
        raise ScopeError(f"unsupported {self.scope} category: {category}")

    def parse_view_key(self, view_key: str) -> ViewSpec:
        category = self.require_category(view_key.split("|", 1)[0])
        if category in DEVELOPMENT_CATEGORIES:
            return parse_view_key(view_key)
        parts = view_key.split("|")
        if len(parts) == 5 and parts[1].isdigit() and parts[4].isdigit():
            view = ViewSpec(category, int(parts[1]), PILOT_SENSOR, PILOT_GENERATOR, int(parts[4]))
            if view.view_key == view_key and view.scene in PILOT_SCENES:
                return view
        raise ValueError(f"not a planned view key: {view_key}")

    @property
    def record(self) -> dict[str, str]:
        """Scope fields for stored outputs. Two-category outputs keep their original format."""

        return {"scope": self.scope} if self.reserved else {}

    def require_record(self, payload: Mapping[str, object]) -> None:
        """Refuse a stored output that was written under another scope."""

        if payload.get("scope") != self.record.get("scope"):
            raise ScopeError(
                f"stored output has scope {payload.get('scope', 'development')}, not {self.scope}"
            )


def category_plan(scope: str) -> CategoryPlan:
    return CategoryPlan(scope, SCOPE_CATEGORIES.get(scope, ()))


DEVELOPMENT_PLAN = category_plan("development")
