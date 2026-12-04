"""Project-scoped, UI-independent editing of structural groups."""

from dataclasses import dataclass

from rdkit import Chem

from chem_markush_engine import automatic_groups, groups_with_exact_count
from chem_review import StructureGroup


@dataclass(frozen=True)
class GroupState:
    groups: tuple[StructureGroup, ...]
    unassigned: tuple[str, ...]
    initial: tuple[StructureGroup, ...]
    compound_ids: tuple[str, ...]

    def signature(self):
        return tuple((group.name, group.members) for group in self.groups), self.unassigned

    def validate(self):
        if not self.groups or any(not group.members for group in self.groups):
            raise ValueError("Каждая структурная группа должна содержать соединения.")
        if len({group.name for group in self.groups}) != len(self.groups):
            raise ValueError("Названия структурных групп должны быть уникальными.")
        members = [member for group in self.groups for member in group.members]
        if self.unassigned or len(members) != len(set(members)) or set(members) != set(self.compound_ids):
            raise ValueError("Распределите каждое соединение ровно в одну группу.")

    def _changed(self, groups, unassigned=None):
        return GroupState(tuple(groups), self.unassigned if unassigned is None else tuple(unassigned),
                          self.initial, self.compound_ids)

    def create(self, name):
        name = name.strip()
        if not name or any(group.name == name for group in self.groups):
            raise ValueError("Укажите новое уникальное название группы.")
        return self._changed((*self.groups, StructureGroup(name, ())))

    def rename(self, old, new):
        new = new.strip()
        if not new or any(group.name == new and group.name != old for group in self.groups):
            raise ValueError("Укажите уникальное название группы.")
        if old not in {group.name for group in self.groups}:
            raise ValueError("Группа не найдена.")
        return self._changed([StructureGroup(new if group.name == old else group.name, group.members)
                              for group in self.groups])

    def delete(self, name):
        selected = next((group for group in self.groups if group.name == name), None)
        if selected is None:
            raise ValueError("Группа не найдена.")
        return self._changed([group for group in self.groups if group.name != name],
                             (*self.unassigned, *selected.members))

    def move(self, members, target):
        moving = set(members)
        if not moving or not moving <= set(self.compound_ids):
            raise ValueError("Выберите существующие соединения.")
        if target is not None and target not in {group.name for group in self.groups}:
            raise ValueError("Группа назначения не найдена.")
        groups = [StructureGroup(group.name, tuple(member for member in group.members
                                                   if member not in moving)) for group in self.groups]
        unassigned = tuple(member for member in self.unassigned if member not in moving)
        if target is None:
            unassigned += tuple(member for member in self.compound_ids if member in moving)
        else:
            groups = [StructureGroup(group.name,
                                     group.members + tuple(member for member in self.compound_ids
                                                           if member in moving)) if group.name == target else group
                      for group in groups]
        return self._changed(groups, unassigned)

    def merge(self, names, name):
        names = set(names)
        if len(names) < 2 or not names <= {group.name for group in self.groups}:
            raise ValueError("Выберите не менее двух групп для объединения.")
        if name not in names and name in {group.name for group in self.groups}:
            raise ValueError("Название уже занято другой группой.")
        if not name.strip():
            raise ValueError("Укажите название объединённой группы.")
        members = {member for group in self.groups if group.name in names for member in group.members}
        merged = StructureGroup(name.strip(), tuple(member for member in self.compound_ids if member in members))
        kept = [group for group in self.groups if group.name not in names]
        return self._changed((*kept, merged))

    def reset(self):
        return GroupState(self.initial, (), self.initial, self.compound_ids)


def initial_groups(compounds, mode="Автоматическая", *, count=None, threshold=0.35,
                   distance_triangle=None):
    ids = tuple(compound["patent_id"] for compound in compounds)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Нужны соединения с уникальной патентной нумерацией.")
    if mode == "Ручная":
        groups = (StructureGroup("Группа 1", ids),)
    else:
        molecules = [Chem.MolFromSmiles(compound["smiles"]) for compound in compounds]
        if any(molecule is None for molecule in molecules):
            raise ValueError("Некорректная структура соединения.")
        clusters = (automatic_groups(molecules, threshold, distances=distance_triangle) if mode == "Автоматическая"
                    else groups_with_exact_count(molecules, count, distance_triangle=distance_triangle) if mode == "Заданное число"
                    else None)
        if clusters is None:
            raise ValueError("Неизвестный режим группировки.")
        groups = tuple(StructureGroup(f"Группа {index}", tuple(ids[i] for i in cluster))
                       for index, cluster in enumerate(clusters, 1))
    return GroupState(groups, (), groups, ids)
