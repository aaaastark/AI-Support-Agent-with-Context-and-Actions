"""Custom tools for the AI customer support agent."""

ORDERS = {
    "123": {
        "status": "Shipped",
        "tracking": "TRK123456",
        "eta": "Feb 30, 2025",
    },
    "456": {
        "status": "Processing",
        "message": "Being prepared for shipment",
    },
    "789": {
        "status": "Delivered",
        "delivered_on": "Feb 25, 2025",
    },
    "101": {
        "status": "Shipped",
        "tracking": "TRK789012",
        "eta": "Mar 2, 2025",
    },
    "202": {
        "status": "Processing",
        "message": "Order received, awaiting fulfillment",
    },
}


def get_order_status(order_id: str) -> dict:
    """Retrieve the current status of a customer order by order ID.

    Args:
        order_id: The order number (e.g., 123, 456).

    Returns:
        Order status details or error dict if not found.
    """
    order_id = str(order_id).strip().lstrip("#")
    return ORDERS.get(order_id, {"error": "Order not found"})
