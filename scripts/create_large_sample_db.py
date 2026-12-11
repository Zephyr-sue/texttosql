"""Create a 24-table Enterprise ERP SQLite database for testing Hybrid RAG at scale."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "enterprise_erp.db"

SCHEMA_AND_DATA = """
PRAGMA foreign_keys = ON;

CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    budget REAL NOT NULL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    email TEXT NOT NULL,
    department_id INTEGER NOT NULL,
    hire_date TEXT NOT NULL,
    salary REAL NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

CREATE TABLE salaries_history (
    history_id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL,
    effective_date TEXT NOT NULL,
    amount REAL NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE attendance (
    attendance_id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL,
    work_date TEXT NOT NULL,
    hours_worked REAL NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE leave_requests (
    leave_id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL,
    leave_type TEXT NOT NULL,
    days INTEGER NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE warehouses (
    warehouse_id INTEGER PRIMARY KEY,
    city TEXT NOT NULL,
    country TEXT NOT NULL,
    capacity INTEGER NOT NULL
);

CREATE TABLE suppliers (
    supplier_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    country TEXT NOT NULL,
    rating REAL NOT NULL
);

CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    product_name TEXT NOT NULL,
    category_id INTEGER NOT NULL,
    supplier_id INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    FOREIGN KEY (category_id) REFERENCES categories(category_id),
    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
);

CREATE TABLE inventory (
    inventory_id INTEGER PRIMARY KEY,
    warehouse_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity_on_hand INTEGER NOT NULL,
    FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    contact_name TEXT NOT NULL,
    country TEXT NOT NULL,
    tier TEXT NOT NULL
);

CREATE TABLE sales_orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    employee_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    total_amount REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES sales_orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    warehouse_id INTEGER NOT NULL,
    shipped_date TEXT NOT NULL,
    carrier TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES sales_orders(order_id),
    FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id)
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    issued_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    paid INTEGER NOT NULL,
    FOREIGN KEY (order_id) REFERENCES sales_orders(order_id)
);

CREATE TABLE payments (
    payment_id INTEGER PRIMARY KEY,
    invoice_id INTEGER NOT NULL,
    payment_date TEXT NOT NULL,
    amount REAL NOT NULL,
    method TEXT NOT NULL,
    FOREIGN KEY (invoice_id) REFERENCES invoices(invoice_id)
);

CREATE TABLE support_tickets (
    ticket_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    assigned_employee_id INTEGER NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (assigned_employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE ticket_comments (
    comment_id INTEGER PRIMARY KEY,
    ticket_id INTEGER NOT NULL,
    author_type TEXT NOT NULL,
    body TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES support_tickets(ticket_id)
);

CREATE TABLE projects (
    project_id INTEGER PRIMARY KEY,
    project_name TEXT NOT NULL,
    department_id INTEGER NOT NULL,
    budget REAL NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

CREATE TABLE project_tasks (
    task_id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL,
    employee_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    hours_estimated REAL NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(project_id),
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE expenses (
    expense_id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    amount REAL NOT NULL,
    expense_date TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id),
    FOREIGN KEY (project_id) REFERENCES projects(project_id)
);

CREATE TABLE marketing_campaigns (
    campaign_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    channel TEXT NOT NULL,
    spend REAL NOT NULL
);

CREATE TABLE leads (
    lead_id INTEGER PRIMARY KEY,
    campaign_id INTEGER NOT NULL,
    company_name TEXT NOT NULL,
    converted INTEGER NOT NULL,
    FOREIGN KEY (campaign_id) REFERENCES marketing_campaigns(campaign_id)
);

CREATE TABLE audit_logs (
    log_id INTEGER PRIMARY KEY,
    actor_email TEXT NOT NULL,
    action TEXT NOT NULL,
    created_at TEXT NOT NULL
);

INSERT INTO departments VALUES (1, 'Engineering', 500000), (2, 'Sales', 300000), (3, 'Support', 200000);
INSERT INTO employees VALUES
    (1, 'Asha', 'Rao', 'asha@erp.local', 1, '2022-01-15', 110000),
    (2, 'Liam', 'Chen', 'liam@erp.local', 2, '2021-06-10', 95000),
    (3, 'Maya', 'Patel', 'maya@erp.local', 3, '2023-03-01', 80000);
INSERT INTO salaries_history VALUES (1, 1, '2022-01-15', 100000), (2, 1, '2024-01-01', 110000);
INSERT INTO attendance VALUES (1, 1, '2025-01-10', 8.0), (2, 2, '2025-01-10', 7.5);
INSERT INTO leave_requests VALUES (1, 3, 'Annual', 3, 'Approved');
INSERT INTO warehouses VALUES (1, 'Seattle', 'USA', 10000), (2, 'Berlin', 'Germany', 8000);
INSERT INTO suppliers VALUES (1, 'Nordic Components', 'Sweden', 4.8), (2, 'Pacific Parts', 'Japan', 4.6);
INSERT INTO categories VALUES (1, 'Hardware'), (2, 'Accessories');
INSERT INTO products VALUES
    (1, 'HW-100', 'Edge Server', 1, 1, 1200.0),
    (2, 'AC-200', 'USB-C Dock', 2, 2, 150.0);
INSERT INTO inventory VALUES (1, 1, 1, 45), (2, 2, 2, 120);
INSERT INTO customers VALUES
    (1, 'Acme Corp', 'John Doe', 'USA', 'Enterprise'),
    (2, 'EuroTech GmbH', 'Anna Muller', 'Germany', 'Mid-Market');
INSERT INTO sales_orders VALUES
    (1, 1, 2, '2025-01-05', 'Shipped', 2550.0),
    (2, 2, 2, '2025-01-12', 'Processing', 1200.0);
INSERT INTO order_items VALUES (1, 1, 1, 2, 1200.0), (2, 1, 2, 1, 150.0), (3, 2, 1, 1, 1200.0);
INSERT INTO shipments VALUES (1, 1, 1, '2025-01-06', 'FedEx');
INSERT INTO invoices VALUES (1, 1, '2025-01-05', '2025-02-05', 1), (2, 2, '2025-01-12', '2025-02-12', 0);
INSERT INTO payments VALUES (1, 1, '2025-01-20', 2550.0, 'Wire');
INSERT INTO support_tickets VALUES (1, 1, 3, 'High', 'Open', '2025-01-15');
INSERT INTO ticket_comments VALUES (1, 1, 'Customer', 'Need firmware update.');
INSERT INTO projects VALUES (1, 'ERP Migration', 1, 150000.0, 'Active');
INSERT INTO project_tasks VALUES (1, 1, 1, 'Schema design', 24.0);
INSERT INTO expenses VALUES (1, 1, 1, 'Travel', 420.5, '2025-01-09');
INSERT INTO marketing_campaigns VALUES (1, 'Q1 Cloud Launch', 'LinkedIn', 15000.0);
INSERT INTO leads VALUES (1, 1, 'Beta Systems', 1), (2, 1, 'Gamma LLC', 0);
INSERT INTO audit_logs VALUES (1, 'asha@erp.local', 'LOGIN', '2025-01-10T09:00:00Z');
"""


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA_AND_DATA)
        conn.commit()
    finally:
        conn.close()
    print(f"Created {DB_PATH} with 24 tables.")


if __name__ == "__main__":
    main()
