"""Skill discovery, explicit package installation and metadata registration."""

from __future__ import annotations

from pathlib import Path

from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.skill.catalog_service import SkillCatalogService
from rosclaw.skill.installer import InstallReceipt, SkillInstaller
from rosclaw.skill.loader import SkillLoader
from rosclaw.skill.resolver import CapabilityResolution, CapabilityResolver
from rosclaw.skill.sources import CatalogHit
from rosclaw.skill_manager.registry import SkillRegistry


class SkillService:
    """One facade over catalog, resolver, installer and runtime registry."""

    def __init__(
        self, home: Path | None = None, runtime_registry: SkillRegistry | None = None
    ) -> None:
        self._home = Path(home) if home is not None else get_rosclaw_home()
        self._catalog = SkillCatalogService.default(self._home)
        self._resolver = CapabilityResolver(self._catalog)
        self._installer = SkillInstaller(self._home, self._catalog)
        self._runtime_registry = runtime_registry or SkillRegistry()
        self._loader = SkillLoader(self._home, self._runtime_registry)

    # Discovery plane -------------------------------------------------

    def search(self, query: str, context: dict | None = None) -> list[CatalogHit]:
        return self._catalog.search(query, context=context)

    def resolve(self, intent: str, context: dict | None = None) -> CapabilityResolution:
        return self._resolver.resolve(intent, context=context)

    def inspect(self, ref: str) -> CatalogHit | None:
        return self._catalog.get(ref)

    # Acquisition plane -------------------------------------------------

    def ensure_installed(self, ref: str) -> InstallReceipt:
        """Install metadata only on an explicit local request."""
        receipt = self._installer.installed(ref) or self._installer.install(ref)
        self._loader.load_installed()
        return receipt

    # Runtime plane -------------------------------------------------

    def list_active(self) -> list[dict]:
        """Skills active in the runtime registry (what MCP should expose)."""
        return [
            {
                "name": e.name,
                "version": e.version,
                "description": e.description,
                "domain": (e.metadata or {}).get("domain", ""),
                "trust": (e.metadata or {}).get("trust", ""),
            }
            for e in self.runtime_registry.list_skills(return_entries=True)
        ]

    @property
    def runtime_registry(self) -> SkillRegistry:
        self._loader.load_installed()
        return self._runtime_registry
