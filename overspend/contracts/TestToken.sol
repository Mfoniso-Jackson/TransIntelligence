// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @dev For tests only. `hook` lets a test act in the middle of a transfer.
contract TestToken {
    mapping(address => uint256) public balanceOf;
    bool public fails;
    address public hook;
    bytes public hookData;
    uint256 public hookTimes;
    uint256 public hookWorked;

    function mint(address to, uint256 amount) external { balanceOf[to] += amount; }
    function setFails(bool yes) external { fails = yes; }
    function setHook(address target, bytes calldata data, uint256 times) external { hook = target; hookData = data; hookTimes = times; }

    function transfer(address to, uint256 amount) external returns (bool) {
        if (fails) return false;
        require(balanceOf[msg.sender] >= amount, "balance");
        balanceOf[msg.sender] -= amount;
        balanceOf[to] += amount;
        if (hookTimes > 0) {
            hookTimes--;
            (bool ok, ) = hook.call(hookData);
            if (ok) hookWorked++;
        }
        return true;
    }
}
