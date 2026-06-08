import numpy as np
import math
import itertools
import networkx as nx
import pennylane as qml


np.random.seed(42)


def create_network_40():
    """Creates 5x8 Grid Network with Capacities (C_uv)."""

    G = nx.grid_2d_graph(5, 8)

    for u, v in G.edges():
        G[u][v]['capacity'] = np.random.randint(5, 13)
        G[u][v]['p_uv'] = np.random.uniform(0.85, 0.99)

    return G


def create_network_30():
    """Creates 5x6 Grid Network with Capacities (C_uv)."""
    G = nx.grid_2d_graph(5, 6)

    for u, v in G.edges():
        G[u][v]['capacity'] = np.random.randint(5, 11)  # channels
        G[u][v]['p_uv'] = np.random.uniform(0.80, 0.99)  # Success Probability p_uv for edge e(u,v)

    return G


def get_path_bottleneck_capacity(path, G):
    """ Eq. (2) : Calculates Path Capacity based on Bottleneck-Prinziple """

    L = len(path) - 1
    if L <= 0:
        return 0

    hop_capacities = []  # C_{l-1, l} for all hops on path
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        hop_capacities.append(G[u][v].get('capacity', 1))

    return min(hop_capacities)  # min Capacity of all subpaths


def path_throughput_rate(path, G, assigned_cap, q_swap=0.92):
    """ Eq. (6) Calculates Expected Throughput EXT using edge-specific p_uv values """

    L = len(path) - 1

    # First Edge with p_uv dynamically from Graph
    u0, v0 = path[0], path[1]
    p_uv_0 = G[u0][v0].get('p_uv', 0.96)  # 0.96 Fallback Value

    # Eq. (1) : Probability Distribution for p_k for k=0,...,C_uv (C_uv here assigned cap + 1 for pre-sorting)
    current_dist = {
        k: math.comb(assigned_cap, k) * (p_uv_0 ** k) * ((1 - p_uv_0) ** (assigned_cap - k))
        for k in range(assigned_cap + 1)
    }

    # Go sequential through Swapping-Nodes
    for i in range(1, L):
        u, v = path[i], path[i + 1]
        p_uv = G[u][v].get('p_uv', 0.96)  # p_uv for current Hop

        next_hop_dist = {
            r: math.comb(assigned_cap, r) * (p_uv ** r) * ((1 - p_uv) ** (assigned_cap - r))
            for r in range(assigned_cap + 1)
        }

        # Entanglement Swapping # to do: genauer anschauen
        new_dist = {}
        for l, p_l in current_dist.items():
            for r, p_r in next_hop_dist.items():
                prob_comb = p_l * p_r
                max_swaps = min(l, r)

                for k_success in range(max_swaps + 1):
                    p_swap_success = (
                            math.comb(max_swaps, k_success)
                            * (q_swap ** k_success)
                            * ((1 - q_swap) ** (max_swaps - k_success))
                    )
                    total_p = prob_comb * p_swap_success
                    new_dist[k_success] = new_dist.get(k_success, 0.0) + total_p
        current_dist = new_dist

    EXT = sum(k * p for k, p in current_dist.items())

    return EXT


def calculate_exact_hop_limit(Fr, F0):
    """ Eq. (10) """

    if Fr <= 0.25: return 20
    if F0 <= 0.25 or Fr > F0: return 1

    f_scaled = (4.0 * F0 - 1.0) / 3.0
    numerator = math.log((Fr - 0.25) / 0.75)
    denominator = math.log(f_scaled)

    hr = max(1, math.floor(numerator / denominator))
    print("hr: ", hr)

    return hr


def check_capacity_allocation(G, scenario):
    """ Eq. (9) """

    edge_usage = {}

    # 1: Collect total bandwidth usage for all paths in network
    for request_paths in scenario:
        for path, cap in request_paths:
            for i in range(len(path) - 1):
                edge = tuple(sorted((path[i], path[i + 1])))  # Sorting ensures (u, v) and (v, u) are the same edge
                edge_usage[edge] = edge_usage.get(edge, 0) + cap

    # 2. Eq. (9)
    for edge, total_cap in edge_usage.items():
        u, v = edge
        if total_cap > G[u][v]["capacity"]:
            return False

    return True


def get_fidelity_data_generator(G, requests, q_swap=0.92):
    """ Generator-based data provision. Instead of storing a huge list, it generates scenarios on demand. (better RAM)"""

    options_per_request = []

    for r in requests:
        # 1. Pre-selecting only paths within hop limit hr
        hr = calculate_exact_hop_limit(r["Fr"], r["F0"])
        paths = list(nx.all_simple_paths(G, r["source"], r["target"], cutoff=hr))

        # Pre-sorting the paths (tested with cap=1) to prevent combinatorial explosion
        paths.sort(key=lambda p: path_throughput_rate(p, G, assigned_cap=1, q_swap=q_swap), reverse=True)

        # Only top k physically optimal paths (throughput maximization)
        top_paths = paths[:3]

        # Generate all valid (path, capacity) pairs
        path_cap_pairs = []
        for path in top_paths:
            bottleneck = get_path_bottleneck_capacity(path, G)
            for cap in range(1, bottleneck + 1):
                path_cap_pairs.append((path, cap))

        # Multi-Path Options (with Slack)
        options = [[]]

        for size in range(1, 4):  # max 3 paths
            for combo in itertools.combinations(top_paths, size):
                # 1. Calculate the capacity ranges specifically for this combination
                cap_choices = []
                for path in combo:
                    bottleneck = get_path_bottleneck_capacity(path, G)
                    cap_choices.append(range(1, bottleneck + 1))

                # 2. * operator to unpack ranges for cross-product
                for caps in itertools.product(*cap_choices):
                    option = [
                        (path, cap)
                        for path, cap in zip(combo, caps)
                    ]
                    options.append(option)

        options_per_request.append(options)

    scenario_generator = itertools.product(*options_per_request)

    return scenario_generator


def make_qnode(n_qubits):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(state_input):
        # Passing the state, which has already been calculated step-by-step in the traditional way,
        # instead of multiplying massive matrices in the circuit

        qml.StatePrep(state_input, wires=range(n_qubits))
        return qml.probs(wires=range(n_qubits))

    return circuit


def simulate_qaoa_memory_efficient(state_F, costs, params, p, n_qubits):
    gammas = params[:p]
    betas = params[p:]

    # Copy Initial State
    current_state = np.array(state_F, dtype=complex)

    for k in range(p):
        # Cost Unitary: Element-wise multiplication (vector * vector)
        current_state = np.exp(1j * gammas[k] * costs) * current_state

        # Mixer Unitary: U_mixer * psi = psi + (e^(-j*beta) - 1) * <state_F, psi> * state_F
        overlap = np.vdot(state_F, current_state)  # scalarproduct
        current_state = current_state + (np.exp(-1j * betas[k]) - 1.0) * overlap * state_F

    dev_circuit = make_qnode(n_qubits)  # Feed final vector into PennyLane for the samples
    return dev_circuit(current_state)


if __name__ == "__main__":
    print("Start...")

    G = create_network_40()

    requests3 = [
        {"source": (0, 0), "target": (4, 7), "Fr": 0.88, "F0": 0.99, "delta_r": 15},
        {"source": (0, 7), "target": (4, 0), "Fr": 0.85, "F0": 0.99, "delta_r": 10},
        {"source": (2, 1), "target": (2, 6), "Fr": 0.90, "F0": 0.99, "delta_r": 8}  # Horizontale Mittellinie
    ]

    requests2 = [
        {"source": (0, 0), "target": (4, 5), "Fr": 0.90, "F0": 0.99, "delta_r": 12},
        {"source": (0, 5), "target": (4, 0), "Fr": 0.88, "F0": 0.99, "delta_r": 10},
        {"source": (2, 0), "target": (2, 5), "Fr": 0.85, "F0": 0.99, "delta_r": 8}
    ]

    requests = [
        {"source": (0, 0), "target": (0, 3), "Fr": 0.75, "F0": 0.98, "delta_r": 10},
        {"source": (0, 1), "target": (2, 2), "Fr": 0.70, "F0": 0.98, "delta_r": 8}
    ]

    # 1. Get Generator
    scenario_iterator = get_fidelity_data_generator(G, requests3)

    # 2. Lazy Filtering for QAOA
    valid_scenarios = []
    costs = []

    print("Filter valid scenarios...")
    for scenario in scenario_iterator:
        if check_capacity_allocation(G, scenario):  # Eq. (9)
            # Utility for current scenario
            total_util = 0.0
            for r_idx, r in enumerate(requests3):
                if scenario[r_idx]:
                    R_total = 0

                    for path, cap in scenario[r_idx]:
                        # Eq. (7) : Calculates Raw Throughput R over all paths for one request
                        R_total += path_throughput_rate(path, G, assigned_cap=cap)

                    # Eq. (8) : Aggregated Utilits (Objective Function)
                    total_util += r["delta_r"] * (1.0 - np.exp(-R_total / r["delta_r"]))

            valid_scenarios.append(scenario)

            lambda_cap = 0.01  # Punishment for blocking too many edges
            capacity_cost = sum(cap for req in scenario for path, cap in req)  # Capacity for current Scenario
            costs.append(-(total_util - lambda_cap * capacity_cost))

            if len(valid_scenarios) >= 2 ** 20:  # (optional) Safety Cap to not use too many qubits
                print("Reached Qubit Limit!")
                break

    M = len(valid_scenarios)
    if M == 0:
        raise ValueError("No valid scenarios found!")

    costs = np.array(costs)
    n_qubits = max(1, math.ceil(math.log2(M)))

    # State-prep
    dim = 2 ** n_qubits

    # create new cost array and populate it with high value (penalty) for the "dead" space
    padded_costs = np.full(dim, 1e4)
    padded_costs[:M] = costs

    state_F = np.zeros(dim, dtype=complex)
    state_F[:M] = 1.0 / np.sqrt(M)

    print(f"-> M={M} valid scenarios found | {n_qubits} Qubits")

    absolute_best_idx = None
    absolute_best_utility = -float('inf')

    for p in [2, 4, 8, 16]:
        params = np.concatenate([np.linspace(0, 1, p), np.linspace(1, 0, p)])

        probs = simulate_qaoa_memory_efficient(state_F, padded_costs, params, p, n_qubits)

        current_best_idx = np.argmax(probs[:M])
        current_best_utility = -costs[current_best_idx]

        if current_best_utility > absolute_best_utility:
            absolute_best_utility = current_best_utility
            absolute_best_idx = current_best_idx

        print(f"p={p:2d} | Expected Error e_L: {probs[:M] @ ((costs[:M] - np.min(costs[:M])) / (0 - np.min(costs[:M]))):.4f}")
        print(f"    -> Best Scenario Index: {current_best_idx} | Utility: {current_best_utility:.4f}")

    best_scenario = valid_scenarios[absolute_best_idx]

    print(f" OPTIMAL ROUTING (Best found Utility: {-costs[absolute_best_idx]:.4f})")
    for i, r in enumerate(requests3):
        paths = best_scenario[i]
        print(f"Request {i}: {len(paths)} Paths activ.")
        for p, cap in paths:
            print(f"  -> Path: {p} | Corresponding Channels: {cap}")
