# Xuanchuang inspection pack template

This unsigned template lives outside the built-in catalog. Supply a reviewed adapter URL,
locked revision and tool bindings, then sign the final manifest and checksums with your
release key and verify them against the operator's trust store. No site trust root is bundled.
The test signs a temporary fixture for a local Git repository and exercises SHADOW only.

The daemon uses a per-device platform URL and API key from ROSCLAW_XUANCHUANG_PLATFORM_URL
and ROSCLAW_XUANCHUANG_PLATFORM_API_KEY. Supply ROSCLAW_XUANCHUANG_ROUTES as a JSON
object containing serial, points (allowed preset IDs), and the five relative path templates.
The keys status, stop and home use {serial}. capture uses {serial} and {camera}. navigate
uses {point}. See the synthetic fixture in tests/robot_pack/test_xuanchuang_executor.py.
Keep this configuration in the trusted daemon environment. Do not expose it to an agent.

A navigation, home or software stop receipt acknowledges dispatch only. Verify arrival or
physical stop separately. Missing feedback requires reconciliation before a retry.
