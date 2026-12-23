"""One NPC storage window, with at most one outstanding transfer."""

from dataclasses import dataclass, field

from tmw_mcp.items import item_name

from .shops import matches_item


STORAGE_TOOLS = {'storage', 'deposit', 'withdraw', 'close_storage'}
CLOSED = ('Error: item storage is closed. Use npc on a nearby chest or talk to a '
          'banker and choose item storage, not the GP deposit or withdrawal menu. '
          'If none is visible, look for a route or ask for directions.')


def storage_spec(action):
    props = {}
    required = []
    description = 'Close open item storage when finished. The NPC may resume talking.'
    if action != 'close_storage':
        props['item'] = {'type': 'string', 'description': 'Exact name or item type ID, not slot'}
        description = 'List open item storage, optionally filtered by item.'
    if action in ('deposit', 'withdraw'):
        source = 'inventory' if action == 'deposit' else 'storage'
        props['index'] = {'type': 'integer', 'minimum': 2 if action == 'deposit' else 1,
                          'description': f'Source slot shown by {source}. Use for duplicate items.'}
        props['count'] = {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 30000},
                                    {'type': 'string', 'enum': ['all']}]}
        required = ['count']
        direction = 'into open storage' if action == 'deposit' else 'from open storage into inventory'
        description = (f'Move one stack {direction} by item or index. If both are given they '
                       'must match. Only for a player request. Never moves GP.')
    return {'name': action, 'description': description, 'parameters': {
        'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}}


@dataclass
class Transfer:
    action: str
    index: int
    item_id: int
    count: int

    def confirmed(self, event, packet):
        if self.action == 'deposit':
            return event == 'storage_add' and (packet.name_id, packet.amount) == (self.item_id, self.count)
        return event == 'storage_remove' and (packet.index, packet.amount) == (self.index, self.count)


@dataclass
class StorageSession:
    results: list[str] = field(default_factory=list)
    pending: Transfer | None = None
    closing: bool = False
    offered: set[str] = field(default_factory=set)

    def observe(self, text):
        # Avoid repeating full inventories in the prompt on repeated inspections.
        if text in self.results:
            self.results.remove(text)
        self.results.append(text)

    def inspect(self, client, selector=''):
        status = client.storage_status
        rows = [f'{i.amount} x {item_name(i.name_id)} (item ID {i.name_id}, slot {idx})'
                for idx, i in client.storage.items()
                if not selector or matches_item(selector, item_name(i.name_id), i.name_id)]
        return f'Storage {status.used}/{status.capacity}: ' + (', '.join(rows) or 'no items found')

    def request(self, client, action, args):
        selector = args.get('item', '')
        if not isinstance(selector, str):
            raise ValueError('Use an item name or type ID string.')
        if action == 'storage' and not args.keys() - {'item'}:
            self.observe(self.inspect(client, selector))
            return
        if (action not in ('deposit', 'withdraw') or args.keys() - {'item', 'index', 'count'}
                or 'count' not in args or not (selector.strip() or 'index' in args)):
            raise ValueError('Specify an item or source slot and a positive quantity or all.')
        source = client.inventory if action == 'deposit' else client.storage
        index = args.get('index')
        if 'index' in args and type(index) is not int:
            raise ValueError('The source slot must be an integer.')
        matches = [(idx, i) for idx, i in source.items()
                   if (index is None or idx == index)
                   and (action == 'withdraw' or not i.equipped)
                   and (not selector or matches_item(selector, item_name(i.name_id), i.name_id))]
        if not matches:
            raise ValueError('No matching stack. Check the source slot and item.')
        if len(matches) > 1:
            slots = ', '.join(str(idx) for idx, _ in matches)
            raise ValueError(f'Matches in slots {slots}. Pass one source index.')
        index, item = matches[0]
        count = item.amount if args['count'] == 'all' else args['count']
        client.transfer_storage(index, count, withdraw=action == 'withdraw')
        self.pending = Transfer(action, index, item.name_id, count)

    def finish_transfer(self, confirmed):
        transfer, self.pending = self.pending, None
        verb = 'Deposited' if transfer.action == 'deposit' else 'Withdrew'
        if not confirmed:
            verb = f'Unconfirmed {transfer.action}, do not retry:'
        source = 'inventory' if transfer.action == 'deposit' else 'storage'
        self.results.append(f'{verb} {transfer.count} x {item_name(transfer.item_id)} '
                            f'from {source} slot {transfer.index}.')
        return self.results[-1]
