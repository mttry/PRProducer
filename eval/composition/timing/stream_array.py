"""Bounded standard-library iteration over a top-level JSON array field."""
import json


def array_items(path, key, chunk_size=65536):
    decoder = json.JSONDecoder()
    with open(path, encoding='utf-8') as f:
        buffer = ''; pos = 0

        def more():
            nonlocal buffer, pos
            chunk = f.read(chunk_size)
            if not chunk: raise ValueError('Unexpected end of JSON: ' + str(path))
            buffer = buffer[pos:] + chunk; pos = 0

        def skip():
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos].isspace(): pos += 1
                if pos < len(buffer): return
                more()

        def take(char):
            nonlocal pos
            skip()
            if buffer[pos] != char: raise ValueError('Expected ' + char)
            pos += 1

        def value():
            nonlocal pos
            skip()
            while True:
                try:
                    result, end = decoder.raw_decode(buffer, pos)
                    # Do not accept a numeric token ending at a chunk boundary.
                    if end == len(buffer) or buffer[end] not in ' \t\r\n,:]}':
                        more(); continue
                    pos = end
                    return result
                except json.JSONDecodeError:
                    more()

        take('{')
        while True:
            skip()
            if buffer[pos] == '}': raise KeyError(key)
            name = value(); take(':')
            if name == key:
                take('[')
                while True:
                    skip()
                    if buffer[pos] == ']': return
                    yield value()
                    skip()
                    if buffer[pos] == ']': return
                    take(',')
                    # Release the previous object while preserving unread data.
                    buffer = buffer[pos:]; pos = 0
            value()
            skip()
            if buffer[pos] == '}': raise KeyError(key)
            take(',')
