import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import requests
from prproducer.creative_asset_grounding import ask


def response(status, headers=None):
    result = requests.Response()
    result.status_code = status
    result.headers.update(headers or {})
    result._content = json.dumps({'choices': [{'message': {'content': '{"ok":true}'},
                                             'finish_reason': 'stop'}]}).encode()
    return result


class ServiceRetryAfterTest(unittest.TestCase):
    def test_503_obeys_retry_after_without_changing_request(self):
        planner = SimpleNamespace(BASE='https://example.invalid/v1', DEFAULT_MODEL='review', _key=lambda: 'test')
        with patch.dict('sys.modules', {'plan': planner}), patch('requests.Session.post',
                side_effect=[response(503, {'Retry-After': '120'}), response(200)]) as post, \
                patch('time.sleep') as sleep:
            result = ask('unchanged criteria', {'query': 'same'})
        self.assertEqual(result, {'ok': True})
        sleep.assert_called_once_with(120)
        self.assertEqual(post.call_args_list[0].kwargs['json'], post.call_args_list[1].kwargs['json'])

    def test_429_waits_at_least_one_capacity_window(self):
        planner = SimpleNamespace(BASE='https://example.invalid/v1', DEFAULT_MODEL='review', _key=lambda: 'test')
        with patch.dict('sys.modules', {'plan': planner}), patch('requests.Session.post',
                side_effect=[response(429), response(200)]), patch('time.sleep') as sleep:
            ask('criteria', {})
        sleep.assert_called_once_with(60)


if __name__ == '__main__':
    unittest.main()
