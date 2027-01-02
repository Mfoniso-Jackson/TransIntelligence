// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IERC20 {
    function transfer(address to, uint256 amount) external returns (bool);
}

/// @title A wallet an AI agent can spend from, but not empty.
/// @notice The last line of defence: these limits hold even if the agent, its
/// prompt and the server that runs it are all taken over. The agent's key can
/// only call `pay`. Everything else belongs to the owner.
contract AgentWallet {
    IERC20 public immutable token;
    address public immutable owner;
    address public agent;
    uint256 public perPayment;
    uint256 public perDay;

    mapping(address => bool) public approved;
    mapping(uint256 => uint256) public spentOn; // day number => amount

    event Paid(address indexed supplier, uint256 amount, bytes32 indexed reference_);
    event Limits(uint256 perPayment, uint256 perDay);
    event Approved(address indexed supplier, bool yes);
    event Agent(address indexed agent);

    error NotOwner();
    error NotAgent();
    error NotApproved(address supplier);
    error OverPaymentLimit(uint256 amount, uint256 limit);
    error OverDailyLimit(uint256 wouldBe, uint256 limit);
    error TransferFailed();

    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    constructor(IERC20 token_, address agent_, uint256 perPayment_, uint256 perDay_) {
        token = token_;
        owner = msg.sender;
        agent = agent_;
        perPayment = perPayment_;
        perDay = perDay_;
    }

    function pay(address supplier, uint256 amount, bytes32 reference_) external {
        if (msg.sender != agent) revert NotAgent();
        if (!approved[supplier]) revert NotApproved(supplier);
        if (amount > perPayment) revert OverPaymentLimit(amount, perPayment);
        uint256 day = block.timestamp / 1 days;
        uint256 total = spentOn[day] + amount;
        if (total > perDay) revert OverDailyLimit(total, perDay);
        spentOn[day] = total; // before the transfer, so a token that calls back gains nothing
        emit Paid(supplier, amount, reference_);
        _send(supplier, amount);
    }

    function approve(address supplier, bool yes) external onlyOwner {
        approved[supplier] = yes;
        emit Approved(supplier, yes);
    }

    function setLimits(uint256 perPayment_, uint256 perDay_) external onlyOwner {
        perPayment = perPayment_;
        perDay = perDay_;
        emit Limits(perPayment_, perDay_);
    }

    /// @notice Give the agent a new key, or `address(0)` to stop it at once.
    function setAgent(address agent_) external onlyOwner {
        agent = agent_;
        emit Agent(agent_);
    }

    function withdraw(uint256 amount) external onlyOwner {
        _send(owner, amount);
    }

    function _send(address to, uint256 amount) private {
        if (!token.transfer(to, amount)) revert TransferFailed();
    }
}
