"""Validate one model decision about carried items before sending any packets."""

from dataclasses import dataclass

from .shops import matches_item


@dataclass(frozen=True)
class ItemStep:
    action: str
    index: int
    name_id: int
    label: str
    count: int
    before: int

    def available(self, inventory):
        item = inventory.get(self.index)
        return (item is not None and item.name_id == self.name_id
                and item.amount == self.before and not item.equipped
                and (self.action != 'use' or item.item_type == 0))


def use_index(inventory, args, item_name):
    """Resolve the same usable slot for planning and execution."""
    if set(args) == {'index'} and type(args['index']) is int:
        index = args['index']
    elif set(args) == {'name'} and isinstance(args['name'], str) and args['name'].strip():
        name = args['name'].strip().casefold()
        matches = [idx for idx, item in inventory.items()
                   if item_name(item.name_id).casefold() == name]
        if len(matches) != 1:
            raise ValueError('Specify one carried usable item by exact name or slot')
        index = matches[0]
    else:
        raise ValueError('Specify one inventory index or item name')
    item = inventory.get(index)
    if (not item or item.amount <= 0 or getattr(item, 'item_type', None) != 0
            or getattr(item, 'equipped', 0)):
        raise ValueError(f'No usable item at inventory index {index}')
    return index


def plan_items(inventory, calls, item_name):
    """Resolve exact slots and reserve quantities in the order the model chose."""
    remaining = {}
    steps = []
    dropped = False
    for call in calls:
        args = call.arguments
        if call.name == 'use':
            index = use_index(inventory, args, item_name)
            count = 1
        elif call.name == 'drop':
            selector = args.get('item')
            if (dropped or set(args) != {'item', 'count'}
                    or not isinstance(selector, str) or not selector.strip()):
                raise ValueError('Choose at most one drop with an exact item name or type ID and quantity')
            matches = [idx for idx, item in inventory.items()
                       if matches_item(selector, item_name(item.name_id), item.name_id)]
            if len(matches) != 1:
                raise ValueError('A drop must identify one inventory stack')
            index = matches[0]
            count = args['count']
            dropped = True
        else:
            raise ValueError('Combine item uses and one drop, optionally followed by a hunt, attack or walk')
        item = inventory[index]
        before = remaining.get(index, item.amount)
        if count == 'all':
            count = before
        if item.equipped or type(count) is not int or not 1 <= count <= min(before, 65535):
            raise ValueError('Item is equipped or quantity unavailable')
        remaining[index] = before - count
        steps.append(ItemStep(call.name, index, item.name_id, item_name(item.name_id), count, before))
    return steps
