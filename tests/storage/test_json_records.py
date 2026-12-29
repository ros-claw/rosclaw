"""The strict JSON reader and pre-serialization checks must agree on portable values."""

import json

import pytest

from rosclaw.utils.files import check_json_fields, parse_json_object, parse_json_value


@pytest.mark.parametrize("raw", [
    '{"id":"first","id":"second"}', r'{"probe":{"x":1,"\u0078":1}}',
    '{"v":1E+309}', '[-1e309]', '{"v":NaN}', '{"v":Infinity}', '[-Infinity]',
    r'{"text":"\ud800"}', r'{"\udfff":"v"}', '{"\udc80":0}', '["\ud800"]',
    "[" * 129 + "0" + "]" * 129,
    '{"k":' * 129 + "{}" + "}" * 129,
    "[" * 65 + '{"k":' * 64 + "0" + "}" * 64 + "]" * 65,
])
def test_ambiguous_or_nonportable_json_never_becomes_a_record(raw):
    with pytest.raises(ValueError):
        parse_json_value(raw)
    for codec in ("utf-8", "utf-16", "utf-32"):
        with pytest.raises(ValueError):
            parse_json_value(raw.encode(codec, errors="surrogatepass"))


@pytest.mark.parametrize("raw", [
    '{"text":"可执行观测","flag":true,"time":0}', r'{"text":"\ud83e\udd16"}',
    '{"key":-1.0e-120,"ok":[false,1,null]}', "[" * 128 + "1" + "]" * 128,
    "[" * 129 + "]" * 129, json.dumps({"markers": "{" * 4096, "long": "b" * 10000}),
    '{"key":"é"}', r'{"text":"\\ud800"}', r'{"\u0000":"\n"}',
])
def test_portable_json_round_trips_exactly(raw):
    value = json.loads(raw)
    check_json_fields(value)
    for text in (raw, raw.encode(), raw.encode("utf-16")):
        assert parse_json_value(text) == value
        if isinstance(value, dict):
            assert parse_json_object(text) == value
        else:
            with pytest.raises(ValueError):
                parse_json_object(text)
