"""Parse local configuration without silently overriding duplicate fields."""

from typing import Any

import yaml


class _UniqueLoader(yaml.SafeLoader):
    """Reject ambiguous keys before PyYAML silently overwrites one."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict:
        if isinstance(node, yaml.MappingNode):
            keys = [
                self.construct_object(k)
                for k, _ in node.value
                if k.tag != "tag:yaml.org,2002:merge"
            ]
            if len(keys) != len(set(keys)):
                raise yaml.YAMLError("Repeated configuration field")
        return super().construct_mapping(node, deep)


class _PlainLoader(_UniqueLoader):
    """Persisted records have no template, merge or reference semantics."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("Aliases are not allowed in records")
        return super().compose_node(parent, index)

    def flatten_mapping(self, node: Any) -> None:
        if any(k.tag == "tag:yaml.org,2002:merge" for k, _ in node.value):
            raise yaml.YAMLError("Merges are not allowed in records")
        super().flatten_mapping(node)


def load_unique_yaml(value: bytes | str, *, plain: bool = False) -> Any:
    return yaml.load(value, Loader=_PlainLoader if plain else _UniqueLoader)
