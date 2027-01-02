import json
import pathlib
from contextlib import contextmanager

import pytest
from eth_tester.exceptions import TransactionFailed
from web3 import EthereumTesterProvider, Web3

BUILD = json.loads((pathlib.Path(__file__).parents[1] / "contracts" / "build.json").read_text())
REF = b"order-1".ljust(32, b"\0")
USD = 10 ** 6


@pytest.fixture
def world():
    w3 = Web3(EthereumTesterProvider())
    owner, agent, shop, thief = w3.eth.accounts[:4]

    def deploy(name, *args):
        c = w3.eth.contract(abi=BUILD[name]["abi"], bytecode=BUILD[name]["bytecode"])
        return w3.eth.contract(w3.eth.wait_for_transaction_receipt(c.constructor(*args).transact({"from": owner})).contractAddress, abi=BUILD[name]["abi"])

    token = deploy("TestToken")
    wallet = deploy("AgentWallet", token.address, agent, 10 * USD, 20 * USD)
    token.functions.mint(wallet.address, 100 * USD).transact({"from": owner})
    wallet.functions.approve(shop, True).transact({"from": owner})
    return w3, token, wallet, owner, agent, shop, thief


@contextmanager
def error(wallet, name):
    """The call must fail with this error of the contract, and no other."""
    entry = next(e for e in BUILD["AgentWallet"]["abi"] if e["type"] == "error" and e["name"] == name)
    code = bytes(Web3.keccak(text=f"{name}({','.join(i['type'] for i in entry['inputs'])})")[:4])
    with pytest.raises(TransactionFailed) as caught:
        yield
    assert repr(code)[2:-1] in str(caught.value)


def test_pays_an_approved_supplier(world):
    _, token, wallet, _, agent, shop, _ = world
    wallet.functions.pay(shop, 10 * USD, REF).transact({"from": agent})
    assert token.functions.balanceOf(shop).call() == 10 * USD


def test_refuses(world):
    _, token, wallet, owner, agent, shop, thief = world
    for name, who, to, amount in (("NotAgent", owner, shop, USD), ("NotAgent", thief, shop, USD), ("NotApproved", agent, thief, USD), ("OverPaymentLimit", agent, shop, 10 * USD + 1)):
        with error(wallet, name):
            wallet.functions.pay(to, amount, REF).transact({"from": who})
    assert token.functions.balanceOf(wallet.address).call() == 100 * USD


def test_daily_limit_resets_the_next_day(world):
    w3, _, wallet, _, agent, shop, _ = world
    for _ in range(2):
        wallet.functions.pay(shop, 10 * USD, REF).transact({"from": agent})
    with error(wallet, "OverDailyLimit"):
        wallet.functions.pay(shop, 1, REF).transact({"from": agent})
    w3.provider.ethereum_tester.time_travel(w3.eth.get_block("latest").timestamp + 86_400)
    wallet.functions.pay(shop, 1, REF).transact({"from": agent})


def test_only_the_owner_changes_anything(world):
    _, token, wallet, owner, agent, shop, thief = world
    f = wallet.functions
    for call in (f.approve(thief, True), f.setLimits(10 ** 30, 10 ** 30), f.setAgent(thief), f.withdraw(1)):
        for who in (agent, thief):
            with error(wallet, "NotOwner"):
                call.transact({"from": who})
    f.setAgent("0x" + "0" * 40).transact({"from": owner})
    with error(wallet, "NotAgent"):
        f.pay(shop, 1, REF).transact({"from": agent})
    f.withdraw(100 * USD).transact({"from": owner})
    assert token.functions.balanceOf(owner).call() == 100 * USD


def test_a_failed_transfer_does_not_use_up_the_limit(world):
    _, token, wallet, owner, agent, shop, _ = world
    token.functions.setFails(True).transact({"from": owner})
    with error(wallet, "TransferFailed"):
        wallet.functions.pay(shop, 10 * USD, REF).transact({"from": agent})
    assert wallet.functions.perDay().call() == 20 * USD
    token.functions.setFails(False).transact({"from": owner})
    for _ in range(2):
        wallet.functions.pay(shop, 10 * USD, REF).transact({"from": agent})


def test_calling_back_during_a_transfer_still_counts_against_the_day(world):
    """The worst case: the token itself holds the agent's key, and pays again from inside a payment."""
    _, token, wallet, owner, _, shop, _ = world
    wallet.functions.setAgent(token.address).transact({"from": owner})
    wallet.functions.setLimits(10 * USD, 10 * USD).transact({"from": owner})
    token.functions.mint(owner, 1).transact({"from": owner})
    token.functions.setHook(wallet.address, wallet.encode_abi("pay", [shop, 10 * USD, REF]), 2).transact({"from": owner})
    token.functions.transfer(shop, 1).transact({"from": owner, "gas": 2_000_000})
    assert token.functions.hookWorked().call() == 1
    assert token.functions.balanceOf(shop).call() == 10 * USD + 1
