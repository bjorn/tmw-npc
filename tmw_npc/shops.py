"""Shop requests bound to a single player order and server price list."""

import re
from dataclasses import dataclass, field

from tmw_mcp.items import item_name

try:
    from tmw_mcp.items import sale_warning
except ImportError:  # Older client versions don't expose sellProtected.
    def sale_warning(item_id):
        return ''

SHOP_TOOLS = {'browse_shop', 'buy', 'sell'}
SHOP_TIMEOUT = 10
DEFAULT_SPEND_LIMIT = 500


def shop_spec(action):
    props = {'shop': {'type': 'string', 'description': 'Choose a shopkeeper from visible NPCs; pass its display name or block ID, not the player wording.'},
             'item': {'type': 'string', 'description': 'Item display name, compact name, or numeric item type ID (not slot)'}}
    required = ['shop']
    if action == 'browse_shop':
        props['list'] = {'type': 'string', 'enum': ['buy', 'sell']}
        description = ('Read prices without trading. Use list=buy for goods the shop sells '
                       'or sell for inventory it will buy. Specify item to quote one item.')
    elif action == 'sell':
        props['index'] = {'type': 'integer', 'minimum': 2, 'description':
                          'Restrict the sale to this inventory slot. Omit for multiple slots.'}
        props['count'] = {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 65535},
                                    {'type': 'string', 'enum': ['all']}]}
        props['min_unit_gp'] = {'type': 'integer', 'minimum': 0, 'description':
                                'Optional minimum acceptable price per item, checked before selling.'}
        required.append('count')
        description = ('Sell only if you decide the sale makes sense. Call once with item and '
                       'the total count or "all" across unequipped copies. For one specific '
                       'slot use index. If given, item must match it. This opens the shop '
                       'and commits at the server price. Browse first if price matters.')
    else:
        props['count'] = {'type': 'integer', 'minimum': 1, 'maximum': 65535}
        required += ['item', 'count']
        description = (f'{action.capitalize()} the exact item and quantity explicitly '
                       'requested by the player. For vague requests only browse prices.')
    return {'name': action, 'description': description, 'parameters': {
        'type': 'object', 'properties': props, 'required': required,
        'additionalProperties': False}}


@dataclass
class Shop:
    action: str
    side: str
    label: str
    npc_id: int
    channel: str
    sender: str
    item: str = ''
    count: int | str = 0
    limit: int = 0
    phase: str = 'approach'
    deadline: float = 0
    slots: dict = field(default_factory=dict)
    quote: str = ''
    item_id: int = 0
    min_unit_gp: int = 0
    agent_sequence: int | None = None

    def current_count(self, client):
        return sum(i.amount for i in client.inventory.values() if i.name_id == self.item_id)

    def price_list(self, client, rows):
        """Return a final report, or submit exactly once and await the reply."""
        offers = []
        for row in rows:
            if self.side == 'buy':
                offers.append((item_name(row.name_id), row.price, row.name_id, row.name_id))
            else:
                idx = row['index']
                slot = client.inventory.get(idx)
                if (slot and not slot.equipped and slot.amount > 0
                        and self.slots.get(idx) == slot.name_id):
                    offers.append((item_name(slot.name_id), row['price'], idx, slot.name_id))
        if self.item:
            matches = [o for o in offers if matches_item(self.item, o[0], o[3])]
            if self.action == 'sell' and not matches:
                for name, _, index, item_id in offers:
                    if self.item == str(index):
                        return (f'I read {self.item} as an item ID. Slot {index} holds '
                                f'{name} (item ID {item_id}). No sale sent.')
            offers = matches
        if not offers:
            return f'{self.label}: no matching items on the {self.side} list.'
        if self.action == 'browse_shop':
            return f'{self.label} ({self.side}, gp each): ' + ', '.join(
                (f'[slot {key}] {name}: {price}{sale_warning(item_id)}'
                 if self.side == 'sell' else f'{name}: {price}')
                for name, price, key, item_id in offers[:12]) + (
                    '; ask about a specific item for more.' if len(offers) > 12 else '.')
        if self.side == 'sell':
            return self._sell(client, offers)
        if len(offers) != 1:
            return f'{self.label}: ambiguous item or stack; no transaction sent.'
        name, price, key, self.item_id = offers[0]
        if type(self.count) is not int or not 1 <= self.count <= 65535:
            return 'Invalid stack quantity; no transaction sent.'
        total = price * self.count
        self.quote = f'{self.count} x {name} for {total} gp at {self.label}'
        if total > self.limit or total > client.player.zeny:
            return f'Not purchased: {self.quote} exceeds the spending limit or balance.'
        self.phase = 'result'
        client.buy_items([(self.count, key)])
        return None

    def _sell(self, client, offers):
        prices = {idx: price for _, price, idx, _ in offers}
        if len(prices) != len(offers):
            return f'{self.label}: duplicate slot in price list. No sale sent.'
        matches = [(idx, client.inventory[idx]) for idx in prices]
        try:
            order = plan_slots(matches, self.count, 65535)
        except ValueError as exc:
            return f'{self.label}: {exc} No sale sent.'
        name, _, _, self.item_id = offers[0]
        lowest = min(prices[idx] for idx, _ in order)
        if lowest < self.min_unit_gp:
            return f'Not sold: {self.label} offers {lowest} gp per {name}, below {self.min_unit_gp} gp.'
        total = sum(prices[idx] * amount for idx, amount in order)
        self.count = sum(amount for _, amount in order)
        source = f'slot {order[0][0]}' if len(order) == 1 else f'{len(order)} slots'
        self.quote = f'{self.count} x {name} from {source} for {total} gp at {self.label}'
        self.phase = 'result'
        client.sell_items(order)
        return None


def plan_slots(matches, count, limit):
    """Allocate an exact quantity across eligible slots of one item type."""
    if not matches:
        raise ValueError('No matching stack. Check the source slot and item.')
    available = sum(item.amount for _, item in matches)
    if count == 'all':
        count = available
    if type(count) is not int or not 1 <= count <= limit:
        raise ValueError(f'Choose a quantity between 1 and {limit}.')
    if len({item.name_id for _, item in matches}) != 1:
        raise ValueError('Different item types match. Specify an item ID or slot.')
    if count == 1 and len(matches) > 1:
        slots = ', '.join(str(idx) for idx, _ in matches)
        raise ValueError(f'Matches in slots {slots}. Pass one source index.')
    if count > available:
        raise ValueError(f'Only {available} available for the requested {count}.')
    order = []
    for idx, item in sorted(matches):
        amount = min(count, item.amount)
        order.append((idx, amount))
        count -= amount
        if not count:
            break
    return order


def matches_item(selector, name, item_id):
    return (selector.strip() == str(item_id) or
            ''.join(selector.casefold().split()) == ''.join(name.casefold().split()))


def authorized_limit(action, text, char_name, item, count, shop, limit):
    """Match a whole directive, not item names or prices invented by the model."""
    if type(count) is not int or not 1 <= count <= 65535 or not item:
        return None
    text = re.sub(r'^' + re.escape(char_name) + r'\b[\s,:!]*', '', text.strip(), flags=re.I)
    words = ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
    qty = str(count) + ('|' + words[count - 1] if count <= len(words) else '')
    if count == 1:
        qty += '|a|an'
    noun = re.escape(item) + ('s?' if count != 1 and not item.endswith('s') else '')
    pattern = (rf'(?:please\s+)?{action}\s+(?:{qty})\s+{noun}'
               rf'(?:\s+(?:from|to|at)\s+{re.escape(shop)})?'
               r'(?:\s+for (?:at most|up to) ([0-9]{1,9}) (?:gp|gold)(?: total)?)?[.!]?')
    m = re.fullmatch(pattern, text, re.I)
    if not m or (m[1] and action != 'buy'):
        return None
    return min(limit, int(m[1])) if m[1] else limit
