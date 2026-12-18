"""Shop requests bound to a single player order and server price list."""

import re
from dataclasses import dataclass, field

from tmw_mcp.items import item_name

try:
    from tmw_mcp.items import sale_warning
except ImportError:  # Older client versions don't expose sellProtected.
    def sale_warning(item_id):
        return ''

STORAGE_TOOLS = {'storage', 'deposit', 'withdraw'}
SHOP_TOOLS = {'browse_shop', 'buy', 'sell'} | STORAGE_TOOLS
SHOP_TIMEOUT = 10
DEFAULT_SPEND_LIMIT = 500


def shop_spec(action):
    if action in STORAGE_TOOLS:
        props = {'item': {'type': 'string', 'description': 'Exact item name or item type ID, not slot'}}
        required = []
        description = 'Check my storage at a visible storage chest. Optionally filter by item.'
        if action != 'storage':
            props['count'] = {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 30000},
                                        {'type': 'string', 'enum': ['all']}]}
            required = ['item', 'count']
            direction = 'from storage to inventory' if action == 'withdraw' else 'from inventory to storage'
            description = (f'Move one stack {direction} at a visible storage chest. '
                           'Use only for a direct player request. Never moves gold.')
        return {'name': action, 'description': description + ' Call alone; the chest closes automatically.',
                'parameters': {'type': 'object', 'properties': props,
                               'required': required, 'additionalProperties': False}}
    props = {'shop': {'type': 'string', 'description': 'Choose a shopkeeper from visible NPCs; pass its display name or block ID, not the player wording.'},
             'item': {'type': 'string', 'description': 'Item display name, compact name, or numeric item type ID (not slot)'}}
    required = ['shop']
    if action == 'browse_shop':
        props['list'] = {'type': 'string', 'enum': ['buy', 'sell']}
        description = ('Read prices without trading. Use list=buy for goods the shop sells '
                       'or sell for inventory it will buy. Specify item to quote one item.')
    elif action == 'sell':
        props['count'] = {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 65535},
                                    {'type': 'string', 'enum': ['all']}]}
        props['min_unit_gp'] = {'type': 'integer', 'minimum': 0, 'description':
                                'Optional minimum acceptable price per item, checked before selling.'}
        required += ['item', 'count']
        description = ('Sell only if you decide the sale makes sense. Call alone with the item '
                       'you want to sell and a positive quantity or "all" for its whole stack. '
                       'This commits the sale at the server price; browse first if price matters.')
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
    source_slot: int = 0
    outcome: str = ''

    def storage_opened(self, client):
        """Issue at most one transfer, using the server's current slot numbers."""
        source = client.inventory if self.action == 'deposit' else client.storage
        rows = [(idx, i, item_name(i.name_id)) for idx, i in sorted(source.items())]
        if self.item:
            rows = [(idx, i, name) for idx, i, name in rows
                    if matches_item(self.item, name, i.name_id)
                    or matches_item(self.item.removesuffix('s'), name, i.name_id)]
        if self.action == 'storage':
            status = client.storage_status
            contents = ', '.join(f'{i.amount} x {name} ({i.name_id})' for _, i, name in rows[:10])
            if len(rows) > 10:
                contents += ', ...'
            return f'Storage {status.used}/{status.capacity}: ' + (contents or 'no items found')
        if len(rows) != 1:
            return 'No transfer sent: specify a single matching stack by name or item type ID.'
        self.source_slot, item, name = rows[0]
        self.item_id = item.name_id
        if self.count == 'all':
            self.count = item.amount
        try:
            client.transfer_storage(self.source_slot, self.count, withdraw=self.action == 'withdraw')
        except ValueError as exc:
            return f'No transfer sent: {exc}.'
        self.quote = f'{self.count} x {name}'
        return ''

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
            offers = [o for o in offers if matches_item(self.item, o[0], o[3])]
        if not offers:
            return f'{self.label}: no matching items on the {self.side} list.'
        if self.action == 'browse_shop':
            return f'{self.label} ({self.side}, gp each): ' + ', '.join(
                f'{name}: {price}{sale_warning(item_id) if self.side == "sell" else ""}'
                for name, price, _, item_id in offers[:12]) + (
                    '; ask about a specific item for more.' if len(offers) > 12 else '.')
        if len(offers) != 1:
            return f'{self.label}: ambiguous item or stack; no transaction sent.'
        name, price, key, self.item_id = offers[0]
        if self.side == 'sell' and price < self.min_unit_gp:
            return f'Not sold: {self.label} offers {price} gp per {name}, below {self.min_unit_gp} gp.'
        if self.side == 'sell' and self.count == 'all':
            self.count = client.inventory[key].amount
        if type(self.count) is not int or not 1 <= self.count <= 65535:
            return 'Invalid stack quantity; no transaction sent.'
        total = price * self.count
        self.quote = f'{self.count} x {name} for {total} gp at {self.label}'
        if self.side == 'buy' and (total > self.limit or total > client.player.zeny):
            return f'Not purchased: {self.quote} exceeds the spending limit or balance.'
        if self.side == 'sell' and client.inventory[key].amount < self.count:
            return f'Not sold: insufficient inventory for {self.quote}.'
        self.phase = 'result'
        if self.side == 'buy':
            client.buy_items([(self.count, key)])
        else:
            client.sell_items([(key, self.count)])
        return None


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
