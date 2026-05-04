"""
Queue Simulation Module — Member 2
DSA Concepts:
  - FIFO Queue (deque) — standard customer queue
  - Priority Queue (heapq) — VIP / express counter
  - Linked List concept — chain of service events
  - Graph adjacency (counter network) — counter load balancing
  - Stacks — undo last assignment
Simulate queue operations and compare counter configurations.
"""

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional
import random
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Customer:
    """Represents a customer in the canteen queue."""
    customer_id: int
    arrival_time: float
    order_type: int          # 0=simple, 1=complex, 2=very complex
    is_vip: bool = False     # Priority queue flag

    @property
    def service_time(self):
        """Service time based on order complexity."""
        base = {0: 1.0, 1: 1.75, 2: 2.75}
        return base.get(self.order_type, 1.0) * (0.8 + random.random() * 0.4)  # ±20% variance

    def __lt__(self, other):
        """For priority queue — VIP first, then arrival time."""
        if self.is_vip != other.is_vip:
            return self.is_vip > other.is_vip
        return self.arrival_time < other.arrival_time

    def __repr__(self):
        names = ['Simple', 'Complex', 'VeryComplex']
        tag = '[VIP]' if self.is_vip else ''
        return f"C#{self.customer_id}{tag}({names[self.order_type]})"


@dataclass
class ServiceEvent:
    """Linked-list node — represents one service event (DSA: Linked List)."""
    customer: Customer
    counter_id: int
    service_start: float
    service_end: float
    waiting_time: float
    next_event: Optional['ServiceEvent'] = field(default=None, repr=False)


class CounterNetwork:
    """
    Graph-based counter network for load balancing.
    DSA: Adjacency list graph — counters as nodes, shared load as edges.
    """
    def __init__(self, num_counters):
        self.num_counters = num_counters
        # Adjacency list — DSA: Dictionary of Lists
        self.adjacency = {i: [] for i in range(num_counters)}
        self.counter_load = [0.0] * num_counters  # Current workload per counter

    def add_load_connection(self, c1, c2):
        """Connect two counters (shared queue zone)."""
        self.adjacency[c1].append(c2)
        self.adjacency[c2].append(c1)

    def get_least_loaded_counter(self, current_time):
        """
        Find counter with earliest free time (BFS-inspired search).
        DSA: Searching on Graph.
        """
        # DSA: Searching — find minimum in list
        return min(range(self.num_counters), key=lambda i: self.counter_load[i])

    def update_load(self, counter_id, free_at):
        """Update counter's workload timestamp."""
        self.counter_load[counter_id] = free_at


# ─────────────────────────────────────────────
# 2. CANTEEN QUEUE SIMULATOR
# ─────────────────────────────────────────────

class CanteenQueue:
    """
    Full canteen queue simulation with:
      - FIFO queue (standard customers)
      - Priority queue (VIP / express)
      - Counter network (load balancing)
      - Service event linked list
      - Assignment stack (undo support)
    """

    def __init__(self, num_counters=3, vip_ratio=0.1):
        """
        Args:
            num_counters: Number of service counters
            vip_ratio: Fraction of VIP customers (priority queue)
        """
        # DSA: FIFO Queue
        self.standard_queue: deque = deque()

        # DSA: Priority Queue (min-heap via heapq)
        self.priority_queue: List = []

        # DSA: Counter Network (Graph)
        self.counter_network = CounterNetwork(num_counters)

        # Build counter connections
        for i in range(num_counters - 1):
            self.counter_network.add_load_connection(i, i + 1)

        # DSA: Stack — track last N assignments (for undo demo)
        self.assignment_stack: List = []

        # DSA: Linked List head for service events
        self.event_head: Optional[ServiceEvent] = None
        self.event_tail: Optional[ServiceEvent] = None

        self.num_counters = num_counters
        self.vip_ratio = vip_ratio
        self.completed: List[dict] = []
        self.current_time = 0.0

    # ── Queue Operations ──

    def enqueue_customer(self, customer: Customer):
        """Add customer to appropriate queue — DSA: Enqueue."""
        if customer.is_vip:
            heapq.heappush(self.priority_queue, customer)  # DSA: Priority Queue
        else:
            self.standard_queue.append(customer)           # DSA: FIFO Queue

    def dequeue_next(self) -> Optional[Customer]:
        """
        Get next customer — VIP first, then FIFO.
        DSA: Priority Queue + FIFO Dequeue.
        """
        if self.priority_queue:
            return heapq.heappop(self.priority_queue)      # DSA: Heap pop
        elif self.standard_queue:
            return self.standard_queue.popleft()           # DSA: FIFO pop
        return None

    def queue_size(self):
        return len(self.standard_queue) + len(self.priority_queue)

    # ── Service Event Linked List ──

    def append_event(self, event: ServiceEvent):
        """Add event to end of linked list — DSA: Linked List insert."""
        if self.event_tail:
            self.event_tail.next_event = event
        else:
            self.event_head = event
        self.event_tail = event

    def traverse_events(self):
        """Traverse all events via linked list — DSA: Linked List traversal."""
        events = []
        node = self.event_head
        while node:
            events.append(node)
            node = node.next_event
        return events

    # ── Assignment Stack ──

    def push_assignment(self, customer_id, counter_id):
        """Record assignment — DSA: Stack push."""
        self.assignment_stack.append((customer_id, counter_id))

    def pop_last_assignment(self):
        """Undo last assignment — DSA: Stack pop."""
        if self.assignment_stack:
            return self.assignment_stack.pop()
        return None

    # ── Main Simulation ──

    def simulate(self, num_customers=30, arrival_rate=0.5, seed=42):
        """
        Simulate full queue operation.

        Args:
            num_customers: Total customers
            arrival_rate: Customers per minute
            seed: Random seed

        Returns:
            Statistics dictionary
        """
        random.seed(seed)

        # Generate customers and enqueue
        for i in range(num_customers):
            arrival = i / arrival_rate + random.uniform(-0.1, 0.1)
            arrival = max(0, arrival)
            order_type = random.choices([0, 1, 2], weights=[5, 3, 2])[0]
            is_vip = random.random() < self.vip_ratio
            customer = Customer(i + 1, arrival, order_type, is_vip)
            self.enqueue_customer(customer)

        # Process all customers
        while self.queue_size() > 0:
            customer = self.dequeue_next()
            if customer is None:
                break

            # Find least loaded counter — DSA: Graph search
            counter_id = self.counter_network.get_least_loaded_counter(self.current_time)
            free_at = self.counter_network.counter_load[counter_id]

            service_start = max(customer.arrival_time, free_at)
            svc_time = customer.service_time
            service_end = service_start + svc_time
            wait_time = service_start - customer.arrival_time

            # Update counter load — DSA: Graph update
            self.counter_network.update_load(counter_id, service_end)

            # Push to assignment stack — DSA: Stack
            self.push_assignment(customer.customer_id, counter_id)

            # Append to linked list — DSA: Linked List
            event = ServiceEvent(
                customer=customer,
                counter_id=counter_id,
                service_start=service_start,
                service_end=service_end,
                waiting_time=wait_time
            )
            self.append_event(event)

            self.completed.append({
                'customer_id': customer.customer_id,
                'is_vip': customer.is_vip,
                'order_type': customer.order_type,
                'arrival_time': customer.arrival_time,
                'waiting_time': wait_time,
                'service_time': svc_time,
                'counter_id': counter_id,
            })

            self.current_time = max(self.current_time, service_end)

        return self.get_statistics()

    def get_statistics(self):
        """Compute simulation statistics."""
        if not self.completed:
            return {}

        waits = [c['waiting_time'] for c in self.completed]
        svcs  = [c['service_time'] for c in self.completed]
        vip_waits = [c['waiting_time'] for c in self.completed if c['is_vip']]
        std_waits = [c['waiting_time'] for c in self.completed if not c['is_vip']]

        total_service = sum(svcs)
        utilization = total_service / (self.current_time * self.num_counters + 1e-9)

        # Counter load distribution
        counter_counts = {}
        for c in self.completed:
            cid = c['counter_id']
            counter_counts[cid] = counter_counts.get(cid, 0) + 1

        return {
            'total_customers': len(self.completed),
            'vip_customers': sum(1 for c in self.completed if c['is_vip']),
            'total_time': round(self.current_time, 2),
            'avg_waiting_time': round(sum(waits) / len(waits), 3),
            'max_waiting_time': round(max(waits), 3),
            'min_waiting_time': round(min(waits), 3),
            'std_waiting_time': round((sum((w - sum(waits)/len(waits))**2 for w in waits) / len(waits))**0.5, 3),
            'avg_service_time': round(sum(svcs) / len(svcs), 3),
            'utilization': round(min(utilization, 1.0), 4),
            'vip_avg_wait': round(sum(vip_waits) / len(vip_waits), 3) if vip_waits else 0,
            'std_avg_wait': round(sum(std_waits) / len(std_waits), 3) if std_waits else 0,
            'counter_distribution': counter_counts,
        }


# ─────────────────────────────────────────────
# 3. COUNTER CONFIGURATION COMPARISON
# ─────────────────────────────────────────────

def compare_counter_configurations(num_people=30, counter_range=None,
                                   save_plots=True, plot_dir='./plots'):
    """
    Compare wait times for different counter configurations.
    DSA: List (counter options), Sorting (best config).

    Returns:
        dict of counter_count -> stats
    """
    if counter_range is None:
        counter_range = list(range(1, 8))   # DSA: List

    print("\n--- Counter Configuration Sensitivity ---")
    results = {}  # DSA: Dictionary

    for n in counter_range:
        q = CanteenQueue(num_counters=n)
        stats = q.simulate(num_customers=num_people, seed=42)
        results[n] = stats
        print(f"  {n} counters: avg wait = {stats['avg_waiting_time']:.2f} min | "
              f"utilization = {stats['utilization']*100:.1f}%")

    # DSA: Sorting — find optimal counter count
    optimal = min(results.items(), key=lambda x: x[1]['avg_waiting_time'])
    print(f"\n✓ Optimal configuration: {optimal[0]} counters "
          f"(avg wait = {optimal[1]['avg_waiting_time']:.2f} min)")

    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Counter Configuration Analysis ({num_people} customers)',
                     fontsize=13, fontweight='bold')

        avg_waits = [results[n]['avg_waiting_time'] for n in counter_range]
        utils     = [results[n]['utilization'] * 100 for n in counter_range]

        axes[0].plot(counter_range, avg_waits, 'o-', color='steelblue', linewidth=2)
        axes[0].axvline(optimal[0], color='red', linestyle='--',
                        label=f'Optimal: {optimal[0]} counters')
        axes[0].set_xlabel('Number of Counters')
        axes[0].set_ylabel('Avg Wait Time (min)')
        axes[0].set_title('Wait Time vs Counter Count')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(counter_range, utils, 'o-', color='darkorange', linewidth=2)
        axes[1].axhline(80, color='red', linestyle='--', label='80% target')
        axes[1].set_xlabel('Number of Counters')
        axes[1].set_ylabel('Counter Utilization (%)')
        axes[1].set_title('Utilization vs Counter Count')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(plot_dir, 'counter_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Counter comparison plot saved: {path}")
        plt.close()

    return results


# ─────────────────────────────────────────────
# 4. REPORT
# ─────────────────────────────────────────────

def run_queue_simulation(num_people=30, num_counters=3, seed=42):
    """Run a single simulation and return stats."""
    q = CanteenQueue(num_counters=num_counters)
    return q.simulate(num_customers=num_people, seed=seed)


def print_simulation_report(num_people=30, num_counters=3):
    """Print formatted simulation report."""
    print("\n" + "═"*55)
    print("  MEMBER 2 — QUEUE SIMULATION (DSA)")
    print("═"*55)
    print(f"\n  Customers: {num_people} | Counters: {num_counters}")
    print(f"  DSA Structures: FIFO Queue, Priority Queue (heap),")
    print(f"  Linked List, Graph (counter network), Stack\n")

    stats = run_queue_simulation(num_people, num_counters)

    if stats:
        print(f"✓ Total processed : {stats['total_customers']} customers")
        print(f"  ├─ VIP (Priority Queue): {stats['vip_customers']}")
        print(f"  └─ Standard (FIFO):      {stats['total_customers'] - stats['vip_customers']}")
        print(f"\n⏱  WAIT TIME STATISTICS:")
        print(f"  Average  : {stats['avg_waiting_time']:.2f} min")
        print(f"  Std Dev  : {stats['std_waiting_time']:.2f} min")
        print(f"  Maximum  : {stats['max_waiting_time']:.2f} min")
        print(f"  Minimum  : {stats['min_waiting_time']:.2f} min")
        print(f"\n  VIP avg wait     : {stats['vip_avg_wait']:.2f} min")
        print(f"  Standard avg wait: {stats['std_avg_wait']:.2f} min")
        print(f"\n🔧 COUNTER STATS:")
        print(f"  Avg service time : {stats['avg_service_time']:.2f} min")
        print(f"  Utilization      : {stats['utilization']*100:.1f}%")
        print(f"  Total sim time   : {stats['total_time']:.2f} min")
        print(f"\n  Counter load distribution (Graph traversal):")
        for cid, count in sorted(stats['counter_distribution'].items()):
            bar = '█' * int(count / stats['total_customers'] * 30)
            print(f"    Counter {cid}: {bar} ({count} customers)")

    return stats


if __name__ == "__main__":
    print_simulation_report(num_people=50, num_counters=3)
    compare_counter_configurations(num_people=50)
    print("\n✓ Simulation complete")
