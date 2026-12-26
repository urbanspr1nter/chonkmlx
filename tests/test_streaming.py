# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for streaming tool-call parser helpers."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.streaming import (partial_marker_suffix_len,
                                 tool_calls_partial)


class StreamingParserTest(unittest.TestCase):
    def test_partial_marker_suffix(self):
        marker = "[TOOL_CALLS]"
        self.assertEqual(partial_marker_suffix_len("hello", marker), 0)
        self.assertEqual(partial_marker_suffix_len("hello [TOOL", marker), 5)
        self.assertEqual(partial_marker_suffix_len("[TOOL_CALLS]", marker), 0)
        self.assertEqual(partial_marker_suffix_len("x[TOOL_CALL", marker), 10)

    def test_incremental_tool_call_args(self):
        raw = ""
        chunks = ["[TOOL_CALLS]get_weather[ARGS]",
                  '{"city": "Par',
                  'is", "days": 3',
                  '} tail']
        seen = []
        for ch in chunks:
            raw += ch
            calls = tool_calls_partial(raw)
            if calls:
                seen.append((calls[0]["name"], calls[0]["args"], calls[0]["closed"]))
        self.assertEqual(seen[0], ("get_weather", "", False))
        self.assertEqual(seen[1][1], '{"city": "Par')
        self.assertEqual(seen[2][1], '{"city": "Paris", "days": 3')
        self.assertEqual(seen[-1], ("get_weather", '{"city": "Paris", "days": 3}', True))

    def test_nested_json_and_escaped_brace(self):
        raw = '[TOOL_CALLS]edit[ARGS]{"path":"a.txt","text":"}{\\"x\\"}"}'
        calls = tool_calls_partial(raw)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["closed"])
        self.assertEqual(calls[0]["args"], '{"path":"a.txt","text":"}{\\"x\\"}"}')

    def test_multiple_calls(self):
        raw = ('[TOOL_CALLS]a[ARGS]{"x":1}[TOOL_CALLS]b[ARGS]{"y":2}')
        calls = tool_calls_partial(raw)
        self.assertEqual([(c["name"], c["args"], c["closed"]) for c in calls],
                         [("a", '{"x":1}', True), ("b", '{"y":2}', True)])
        # Second call partial while first complete.
        calls2 = tool_calls_partial(raw.split('[TOOL_CALLS]b')[0] + '[TOOL_CALLS]b[ARGS]{"y":')
        self.assertEqual(len(calls2), 2)
        self.assertFalse(calls2[1]["closed"])
        self.assertEqual(calls2[1]["args"], '{"y":')


if __name__ == "__main__":
    unittest.main()
