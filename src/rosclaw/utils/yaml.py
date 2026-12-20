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


def load_unique_yaml(value: bytes | str) -> Any:
    return yaml.load(value, Loader=_UniqueLoader)
