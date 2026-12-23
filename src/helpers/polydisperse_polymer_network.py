import numpy as np
import numpy.typing as npt
from src.helpers.chain_segment_number_dispersity import (
    master_p_n_func,
    p_n_init_func
)
from src.helpers.chain_segment_number import n_init_func
from src.helpers.polymer_network import (
    em_arg_en_func,
    en_tot_arg_en_func
)
from src.helpers.simulation_box import (
    A_or_V_arg_rho_func,
    L_arg_A_or_V_func,
    mic_func
)
from src.descriptors.descriptors import core_pb_edge_id
from src.helpers.graph_analysis import (
    lexsorted_edges,
    sparse_nghbr_arr_largest_connected_component,
    edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr,
    sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr
)
from src.helpers.polymer_parameters import (
    get_bead_density,
    get_bead_length
)
from pylimer_tools_cpp import (
    MCUniverseGenerator,
    MoleculeType,
    Universe
)
from pylimer_tools.calc.miller_macosko_theory import predict_p_from_w_sol

def crosslinked_polydisperse_end_linked_polymer_network_universe(
        polymer_comp: str,
        n_init: str,
        n: tuple[float],
        p_n_dist: str,
        p_n_p_args: tuple[float],
        p_n_n_args: tuple[float],
        en: int,
        f: int,
        chi: float,
        cnvrsn: float,
        cnvrsn_param: str,
        relax_clnks: bool) -> Universe:
    """Cross-linked polydisperse end-linked polymer network universe.

    This function generates a cross-linked polydisperse end-linked
    polymer network universe.

    Polymer chain segments are denoted as type 1, and crosslinkers are
    denoted as type 2.

    Args:
        polymer_comp (str): Polymer name.
        n_init (str): Short-hand description for the salient chain segment number initialization protocol; either "explicit" or "linspace".
        n (tuple[float]): Salient chain segment numbers, or information needed to properly initialize the salient chain segment numbers.
        p_n_dist (str): Short-hand name for the selected polymer chain segment number probability distribution function.
        p_n_p_args (tuple[float]): Probability-related arguments packaged in a float tuple for the polymer chain segment number probability distribution function.
        p_n_n_args (tuple[float]): Chain segment number-related argments packaged in an int tuple for the polymer chain segment number probability distribution function.
        en (int): Number of cross-linkers.
        f (int): Maximum cross-linker degree/functionality.
        chi (float): Stoichiometric imbalance between the number of cross-linker sites and the number of chain ends.
        cnvrsn (float): Conversion parameter; either the extent of polymerization, the gel/network fraction, or the soluble fraction.
        cnvrsn_param (str): String indicating the identity of the conversion parameter; either the extent of polymerization ("xi"), the gel/network fraction ("gel_frac"), or the soluble fraction ("sol_frac").
        relax_clnks (bool): Boolean indicating if the cross-link positions in the network ought to be in their relaxed state (if True) or in their as-polymerized unrelaxed state (if False).
    
    Returns:
        Universe: Cross-linked polydisperse end-linked polymer network
        universe.

    """
    # Create a default random number generator
    rng = np.random.default_rng()

    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Extract polymer density and bead length
    rho_en_tot = get_bead_density(polymer_comp) # en/nm^3
    b = get_bead_length(polymer_comp) # nm
    
    # Initialize the salient polymer chain segment numbers
    n, _ = n_init_func(n_init, n)

    # Acquire the specified polymer chain segment number probability
    # distribution function
    p_n_func = master_p_n_func(p_n_dist)
    
    # Initialize and normalize the polymer chain segment number
    # probability distribution array
    p_n = p_n_init_func(n, p_n_dist, p_n_func, p_n_p_args, p_n_n_args)
    p_n /= np.sum(p_n, dtype=float)
    
    # Number of polymer chains
    em = int(em_arg_en_func(1.*en, 1.*f, chi))

    # Polymer chain segment number in each chain, as integer values
    # (calculated as the ceiling of the provided polymer chain segment
    # numbers)
    n_chns = rng.choice(np.ceil(n).astype(int), size=em, p=p_n)

    # Polymer chain segment particles in each chain, as integer values,
    # assuming that the provided polymer chain segment number refers to
    # that for precursor chains prior to cross-linking
    nu_chns = n_chns - 1
    assert np.all(np.greater_equal(nu_chns, 1))

    # Number of polymer chain segment particles
    en_nu = np.sum(nu_chns)

    # Number of atoms/particles in the polymer network universe
    en_tot = int(en_tot_arg_en_func(en_nu, en))

    # Initialize three-dimensional polymer network universe box
    V = A_or_V_arg_rho_func(en_tot, rho_en_tot) # en/(en/nm^3) = nm^3
    L = L_arg_A_or_V_func(3, V) # nm, nm, nm
    assert np.allclose(L, L[0]*np.ones(3))
    generator = MCUniverseGenerator(*L) # nm, nm, nm
    generator.set_bead_distance(b) # nm

    # Add polymer chains and cross-linkers
    generator.add_strands(nr_of_strands=em, strand_lengths=nu_chns)
    generator.add_crosslinkers(
        en, crosslinker_functionality=f, crosslinker_type=clnkr_type
    )
    
    # Link polymer chains and cross-linkers as per the specified
    # conversion parameter
    if cnvrsn_param == "xi":
        generator.link_strands_to_conversion(crosslinker_conversion=cnvrsn)
    elif cnvrsn_param == "gel_frac":
        generator.link_strands_to_soluble_fraction(soluble_fraction=1.-cnvrsn)
    elif cnvrsn_param == "sol_frac":
        generator.link_strands_to_soluble_fraction(soluble_fraction=cnvrsn)
    else:
        error_str = (
            "The specified conversion parameter must be either the "
            + "extent of polymerization (i.e., cross-linker "
            + "conversion), ''xi'', the gel/network fraction, "
            + "''gel_frac'', or the soluble fraction, ''sol_frac''."
        )
        raise ValueError(error_str)

    # If called for, relax crosslink positions for better equilibration
    if relax_clnks: generator.relax_crosslinks()

    # Return polymer network universe
    return generator.get_universe()

def crosslinked_polydisperse_end_linked_phantom_polymer_network(
        polymer_comp: str,
        universe: Universe) -> tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Cross-linked polydisperse end-linked phantom polymer network.

    This function takes in a cross-linked polydisperse end-linked
    polymer network, deduces its phantom polymer network representation,
    and returns a set of descriptors capturing the salient
    characteristics of this phantom polymer network representation.
    Polymer chain segments are denoted as type 1, and crosslinkers are
    denoted as type 2.

    Args:
        polymer_comp (str): Polymer name.
        universe (Universe): Cross-linked polydisperse end-linked polymer network universe.
    
    Returns:
        tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        Polymer density (in units of particle number/nm^3), bead/segment
        distance (in units of nm), 1D array with dim float entries of
        the simulation box side lengths (in units of nm), 2D array with
        (en_core_nodes, 3) float entries corresponding to the coordinate
        of each node in the phantom polymer network, 1D array with
        en_core_nodes int entries of the type of each node in the
        phantom polymer network, 2D array with (em_chns_with_clnks, 2)
        int entries corresponding to the phantom polymer chains/edges
        array, 2D array with (em_chns_with_clnks, 3) float entries of
        the phantom polymer chain end-to-end vector components, 1D array
        with em_chns_with_clnks float entries of the number of chain
        segments in each phantom polymer chain.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Extract polymer density and bead length
    rho_en_tot = get_bead_density(polymer_comp) # en/nm^3
    b = get_bead_length(polymer_comp) # nm

    # Get the box bounding the polymer network universe
    L = universe.get_box().get_l() # nm, nm, nm
    assert np.allclose(L, L[0]*np.ones(3))

    # Get atoms/particles from the polymer network universe. Atom ids
    # are 1-indexed.
    atoms = universe.get_atoms()
    
    # Get polymer chains connected to at least one cross-linker from the
    # polymer network universe
    chns_with_clnks = universe.get_chains_with_crosslinker(clnkr_type)
    em_chns_with_clnks = len(chns_with_clnks)
    em = 0
    for indx in range(em_chns_with_clnks):
        if len(chns_with_clnks[indx]) >= 2: em += 1
    
    # Initialize polymer chain arrays
    conn_chns = np.empty((em, 2), dtype=int)
    r_chns = np.empty((em, 3))
    n_chns = np.empty(em)

    # Assess each polymer chain connected to at least one cross-linker
    chn_indx = 0
    for indx in range(em_chns_with_clnks):
        chn = chns_with_clnks[indx]
        if len(chn) >= 2:
            # Phantom network chain/edge array
            chn_ends = chn.get_strand_ends(
                crosslinker_type=clnkr_type, close_loop=True)
            conn_chns[chn_indx, 0] = chn_ends[0].get_id() # 1-indexed
            conn_chns[chn_indx, 1] = chn_ends[1].get_id() # 1-indexed

            # End-to-end chain vector (crossing periodic boundaries),
            # directed from initial atom to final atom
            chn_atoms = chn.get_atoms_lined_up(
                crosslinker_type=clnkr_type, close_loop=True)
            r_chn = np.zeros(3)
            if chn.get_strand_type() != MoleculeType.PRIMARY_LOOP:
                for chn_atom_indx in range(len(chn_atoms)-1):
                    chn_atom_0_coord = mic_func(
                        chn_atoms[chn_atom_indx].get_coordinates(), L)
                    chn_atom_1_coord = mic_func(
                        chn_atoms[chn_atom_indx+1].get_coordinates(), L)
                    chn_atom_1_pb_coord, _ = core_pb_edge_id(
                        chn_atom_0_coord, chn_atom_1_coord, L)
                    r_bond = chn_atom_1_pb_coord - chn_atom_0_coord
                    r_chn += r_bond
            r_chns[chn_indx] = r_chn

            # Number of chain segments
            n_chns[chn_indx] = chn.get_nr_of_bonds() * 1.

            chn_indx += 1
    
    conn_chns -= 1 # one-indexed -> zero-indexed

    # Get node information
    core_nodes = np.unique(conn_chns)
    en_core_nodes = np.shape(core_nodes)[0]

    # Initialize node arrays
    coords = np.empty((en_core_nodes, 3))
    core_nodes_type = np.empty(en_core_nodes, dtype=int)
    for core_node_indx in range(en_core_nodes):
        atom = atoms[core_nodes[core_node_indx]]
        coords[core_node_indx] = mic_func(atom.get_coordinates(), L)
        core_nodes_type[core_node_indx] = atom.get_type()
    
    # Construct an array that returns the index for each core node
    # number
    core_nodes_indcs = -1 * np.ones(np.max(core_nodes)+1, dtype=int)
    core_nodes_indcs[core_nodes] = np.arange(en_core_nodes, dtype=int)

    # Update all original core node values with updated core node values
    # for each chain
    for chn_indx in range(em_chns_with_clnks):
        conn_chns[chn_indx, 0] = int(core_nodes_indcs[conn_chns[chn_indx, 0]])
        conn_chns[chn_indx, 1] = int(core_nodes_indcs[conn_chns[chn_indx, 1]])
    
    # Lexicographically sort the chains, end-to-end chain vectors, and
    # chain segment numbers
    conn_chns, lexsort_indcs = lexsorted_edges(conn_chns)
    r_chns = r_chns[lexsort_indcs]
    n_chns = n_chns[lexsort_indcs]

    return rho_en_tot, b, L, coords, core_nodes_type, conn_chns, r_chns, n_chns

def crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
        en: int,
        k_max: int,
        core_nodes_type: npt.NDArray[np.int64],
        conn_chns: npt.NDArray[np.int64],
        r_chns: npt.NDArray[np.float64],
        n_chns: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], int, int, float]:
    """Cross-linked polydisperse end-linked phantom polymer network gel.

    This function extracts the gel component of a cross-linked
    polydisperse end-linked phantom polymer network. Polymer chain
    segments are denoted as type 1, and crosslinkers are denoted as type
    2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        k_max (int): Maximum node degree/functionality.
        core_nodes_type: (npt.NDArray[np.int64]): 1D array with en int entries of the type of each node in the phantom polymer network.
        conn_chns: (npt.NDArray[np.int64]): 2D array with (em, 2) int entries corresponding to the original as-provided phantom polymer network chains/edges array.
        r_chns: (npt.NDArray[np.float64]): 2D array with (em, 3) float entries of the original as-provided phantom polymer network chain end-to-end vector components.
        n_chns: (npt.NDArray[np.float64]): 1D array with em float entries of the number of chain segments in each original as-provided phantom polymer network chain.
    
    Returns:
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float]:
        2D array with (em_gel, 2) int entries corresponding to the
        chains/edges array of the phantom polymer network gel, 2D array
        with (em_gel, 3) float entries of the end-to-end vector
        components for each chain of the phantom polymer network gel, 1D
        array with em_gel float entries of the number of chain segments
        in each chain of the phantom polymer network gel, the number of
        cross-linkers in the phantom polymer network gel, the number of
        polymer chains in the phantom polymer network gel, and the
        number of polymer chain segments in the phantom polymer network
        gel.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Extract the cross-linked polydisperse end-linked phantom polymer
    # network gel via extracting the largest connected component of the
    # phantom network
    conn_chns_gel, r_chns_gel = sparse_nghbr_arr_largest_connected_component(
        en, k_max, conn_chns, binary_edges_type=None, edges_attr=r_chns,
        antisymmtry=True)
    _, n_chns_gel = sparse_nghbr_arr_largest_connected_component(
        en, k_max, conn_chns, binary_edges_type=None, edges_attr=n_chns,
        antisymmtry=False)
    
    # Gather the number of cross-linkers, number of polymer chains, and
    # number of polymer chain segments in the cross-linked polydisperse
    # end-linked phantom polymer network gel
    en_gel = int(
        np.count_nonzero(core_nodes_type[np.unique(conn_chns_gel)]==clnkr_type))
    em_gel = np.shape(conn_chns_gel)[0]
    en_n_gel = np.sum(n_chns_gel)

    return conn_chns_gel, r_chns_gel, n_chns_gel, en_gel, em_gel, en_n_gel

def yasuda_morita_procedure(
        A: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], int, int, int]:
    """Yasuda-Morita procedure.
    
    This function applies the Yasuda-Morita procedure to yield the
    elastically-effective network satisfying the Scanlan-Case criteria.

    Args:
        A (npt.NDArray[np.int64]): 2D array with (en, en) int entries of the adjacency matrix (with no multiedges).
    
    Returns:
        tuple[npt.NDArray[np.int64], int, int, int]: 2D array with
        (en, en) int entries of the adjacency matrix of the
        elastically-effective network (with no multiedges), the number
        of bridge center nodes in the as-provided polymer network, the
        number of dangling nodes in the as-provided polymer network, and
        the number of primary loops in the as-provided polymer network.
    
    """
    # Initialize network feature counters
    num_bridge_center_nodes = 0
    num_dangling_nodes = 0
    num_primary_loops = 0

    # Gather nodes
    en = np.shape(A)[0]
    nodes = np.arange(en, dtype=int)

    # Yasuda-Morita procedure
    while True:
        # Initialize trackers
        bridge_center_node_elim = False
        dangling_node_elim = False
        loop_elim = False
        
        # Bridge center node elimination
        for center_node in range(en):
            center_node = int(center_node)
            # Edges excluding self-loops
            A_row = np.delete(A[center_node, :], center_node, axis=0)
            A_row_nodes = np.delete(nodes, center_node, axis=0)
            # Check if node is a bridge center node
            if np.sum(A_row) == 2:
                bridge_center_node_elim = True
                # Check if the bridge bridges the same two nodes, and
                # thus is actually a bridging loop
                if np.size(np.where(A_row == 2)[0]) > 0:
                    root_node = int(A_row_nodes[np.where(A_row == 2)[0][0]])
                    # Eliminate the bridge center node from the network
                    A[root_node, center_node] = 0
                    A[center_node, root_node] = 0
                    # Add loop to root node
                    A[root_node, root_node] += 2
                # Otherwise, the bridge bridges two distinct nodes
                else:
                    # Identify all nodes involved in the bridge
                    bridge_nodes = A_row_nodes[np.where(A_row == 1)[0]]
                    left_node = int(bridge_nodes[0])
                    right_node = int(bridge_nodes[1])
                    # Eliminate the bridge center node from the network
                    A[left_node, center_node] = 0
                    A[center_node, right_node] = 0
                    A[right_node, center_node] = 0
                    A[center_node, left_node] = 0
                    # Ensure bridge remains intact in the network
                    A[left_node, right_node] += 1
                    A[right_node, left_node] += 1
                # Count bridge center node network feature
                num_bridge_center_nodes += 1
                break
        if bridge_center_node_elim: continue
        else:
            
            # Dangling node elimination
            for dangling_node in range(en):
                dangling_node = int(dangling_node)
                # Edges excluding self-loops
                A_row = np.delete(A[dangling_node, :], dangling_node, axis=0)
                A_row_nodes = np.delete(nodes, dangling_node, axis=0)
                # Check if node is a dangling node
                if np.sum(A_row) == 1:
                    dangling_node_elim = True
                    # Identify the root node for the dangling node
                    root_node = int(A_row_nodes[np.where(A_row == 1)[0][0]])
                    # Eliminate the dangling node from the network
                    A[root_node, dangling_node] = 0
                    A[dangling_node, root_node] = 0
                    # Count dangling node network feature
                    num_dangling_nodes += 1
                    break
            if dangling_node_elim: continue
            else:
                
                # Loop elimination
                for node in range(en):
                    node = int(node)
                    if A[node, node] >= 2:
                        loop_elim = True
                        # Eliminate the loop from the network
                        A[node, node] -= 2
                        # Count primary loop network feature
                        num_primary_loops += 1
                        break
                if loop_elim: continue
                else: break # Yasuda-Morita procedure has finished

    return A, num_bridge_center_nodes, num_dangling_nodes, num_primary_loops

def elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_multichain_eval(
        en: int,
        num_multichains: int,
        sparse_nghbr_arr: npt.NDArray[np.int64],
        sparse_nghbr_r_chns_arr: npt.NDArray[np.float64],
        sparse_nghbr_n_chns_arr: npt.NDArray[np.float64],
        naive_sparse_nghbr_n_chns_arr: npt.NDArray[np.float64]) -> tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Multichain evaluation subroutine for the elastically-effective
    cross-linked polydisperse end-linked phantom polymer network gel
    extraction procedure.

    This function evaluates all of the nodes in a cross-linked
    polydisperse end-linked phantom polymer network gel to determine if
    a given node connects to a multichain feature. If so, the multichain
    is converted to an effective/equivalent chain via the parallel
    spring model. Polymer chain segments are denoted as type 1, and
    crosslinkers are denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        num_multichains (int): Number of multichain features that have been encountered in the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_arr (npt.NDArray[np.int64]): Symmetric sparse neighbor array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_r_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain end-to-end vector array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        naive_sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor naive chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
    
    Returns:
        tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        Boolean flag indicating if a multichain feature was encountered,
        number of multichain features that have been encountered in the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure, symmetric
        sparse neighbor array of the cross-linked polydisperse
        end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure, corresponding
        (symmetric) sparse neighbor chain end-to-end vector array of the
        cross-linked polydisperse end-linked phantom polymer network
        undergoing the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        corresponding (symmetric) sparse neighbor chain segment number
        array of the cross-linked polydisperse end-linked phantom
        polymer network undergoing the elastically-effective
        cross-linked polydisperse end-linked phantom polymer network gel
        extraction procedure, corresponding (symmetric) sparse neighbor
        naive chain segment number array of the cross-linked
        polydisperse end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure.

    """
    multichain_cnvrsn = False
    for node in range(en):
        # Node is connected to at least one other node
        if np.count_nonzero(sparse_nghbr_arr[node]) > 0:
            # Gather unique neighbor nodes and the number of connections
            # that exist with each unique neighbor node
            nghbr_nodes, chn_order = np.unique(
                sparse_nghbr_arr[node, np.nonzero(sparse_nghbr_arr[node])[0]],
                return_counts=True)
            # Avoid primary loop chains (which will be addressed
            # separately)
            nghbr_nodes, chn_order = (
                nghbr_nodes[nghbr_nodes!=node+1], chn_order[nghbr_nodes!=node+1]
            )
            # Gather unique neighbor nodes with multiple connections
            nghbr_nodes, chn_order = (
                nghbr_nodes[chn_order>1], chn_order[chn_order>1]
            )
            # At least one multichain exists
            if np.size(nghbr_nodes) > 0:
                multichain_cnvrsn = True
                for nghbr_node in np.nditer(nghbr_nodes):
                    nghbr_node = int(nghbr_node)
                    # Gather neighbor node indices
                    nghbr_node_k_indcs = (
                        np.where(sparse_nghbr_arr[node] == nghbr_node)[0]
                    )
                    # Use the parallel spring model to calculate the
                    # effective/equivalent chain segment number in the
                    # effective/equivalent chain, noting that the chain
                    # segment number is a measure of spring compliance
                    n_chn = np.reciprocal(
                        np.sum(
                            np.reciprocal(
                                sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs]*1.)))
                    # Calculate naive chain segment number in the
                    # effective/equivalent chain
                    naive_n_chn = np.sum(
                        sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs])
                    # Convert/Eliminate the multichain to a single
                    # effective/equivalent chain
                    sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs[0]] = n_chn
                    naive_sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs[0]] = (
                        naive_n_chn
                    )
                    sparse_nghbr_arr[node, nghbr_node_k_indcs[1:]] = 0
                    sparse_nghbr_r_chns_arr[node, nghbr_node_k_indcs[1:]] = 0.
                    sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs[1:]] = 0.
                    naive_sparse_nghbr_n_chns_arr[node, nghbr_node_k_indcs[1:]] = (
                        0.
                    )
                    # Address the symmetric duplicate multichain
                    symmtrc_node, symmtrc_nghbr_node = nghbr_node - 1, node + 1
                    # Gather symmetric neighbor node indices
                    symmtrc_nghbr_node_k_indcs = (
                        np.where(sparse_nghbr_arr[symmtrc_node] == symmtrc_nghbr_node)[0]
                    )
                    # Convert/Eliminate the symmetric duplicate
                    # multichain to a single effective/equivalent chain
                    sparse_nghbr_n_chns_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[0]] = (
                        n_chn
                    )
                    naive_sparse_nghbr_n_chns_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[0]] = (
                        naive_n_chn
                    )
                    sparse_nghbr_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[1:]] = (
                        0
                    )
                    sparse_nghbr_r_chns_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[1:]] = (
                        0.
                    )
                    sparse_nghbr_n_chns_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[1:]] = (
                        0.
                    )
                    naive_sparse_nghbr_n_chns_arr[symmtrc_node, symmtrc_nghbr_node_k_indcs[1:]] = (
                        0.
                    )
                    # Sort the symmetric duplicate node row of the
                    # sparse neighbor array and the sparse neighbor
                    # chain segment number arrays
                    sort_indcs = np.argsort(sparse_nghbr_arr[symmtrc_node])
                    sparse_nghbr_arr[symmtrc_node] = (
                        sparse_nghbr_arr[symmtrc_node, sort_indcs]
                    )
                    sparse_nghbr_r_chns_arr[symmtrc_node] = (
                        sparse_nghbr_r_chns_arr[symmtrc_node, sort_indcs]
                    )
                    sparse_nghbr_n_chns_arr[symmtrc_node] = (
                        sparse_nghbr_n_chns_arr[symmtrc_node, sort_indcs]
                    )
                    naive_sparse_nghbr_n_chns_arr[symmtrc_node] = (
                        naive_sparse_nghbr_n_chns_arr[symmtrc_node, sort_indcs]
                    )
                    # Count multichain network feature
                    num_multichains += 1
                # Sort the node row of the sparse neighbor array and the
                # sparse neighbor chain segment number arrays
                sort_indcs = np.argsort(sparse_nghbr_arr[node])
                sparse_nghbr_arr[node] = sparse_nghbr_arr[node, sort_indcs]
                sparse_nghbr_r_chns_arr[node] = (
                    sparse_nghbr_r_chns_arr[node, sort_indcs]
                )
                sparse_nghbr_n_chns_arr[node] = (
                    sparse_nghbr_n_chns_arr[node, sort_indcs]
                )
                naive_sparse_nghbr_n_chns_arr[node] = (
                    naive_sparse_nghbr_n_chns_arr[node, sort_indcs]
                )
                break
    return (
        multichain_cnvrsn, num_multichains, sparse_nghbr_arr,
        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
        naive_sparse_nghbr_n_chns_arr
    )

def elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_bridge_center_node_eval(
        en: int,
        num_bridge_center_nodes: int,
        sparse_nghbr_arr: npt.NDArray[np.int64],
        sparse_nghbr_r_chns_arr: npt.NDArray[np.float64],
        sparse_nghbr_n_chns_arr: npt.NDArray[np.float64],
        naive_sparse_nghbr_n_chns_arr: npt.NDArray[np.float64]) -> tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Bridge center node evaluation subroutine for the
    elastically-effective cross-linked polydisperse end-linked phantom
    polymer network gel extraction procedure.

    This function evaluates all of the nodes in a cross-linked
    polydisperse end-linked phantom polymer network gel to determine if
    a given node is a bridge center node. If so, the bridge center node
    is eliminated and the two chains connecting to it are consolidated
    and converted to an effective/equivalent chain via the series spring
    model. Polymer chain segments are denoted as type 1, and
    crosslinkers are denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        num_bridge_center_nodes (int): Number of bridge center nodes that have been encountered in the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_arr (npt.NDArray[np.int64]): Symmetric sparse neighbor array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_r_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain end-to-end vector array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        naive_sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor naive chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
    
    Returns:
        tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        Boolean flag indicating if a bridge center node was encountered
        and eliminated, number of bridge center nodes that have been
        encountered in the elastically-effective cross-linked
        polydisperse end-linked phantom polymer network gel extraction
        procedure, symmetric sparse neighbor array of the cross-linked
        polydisperse end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure, corresponding
        (symmetric) sparse neighbor chain end-to-end vector array of the
        cross-linked polydisperse end-linked phantom polymer network
        undergoing the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        corresponding (symmetric) sparse neighbor chain segment number
        array of the cross-linked polydisperse end-linked phantom
        polymer network undergoing the elastically-effective
        cross-linked polydisperse end-linked phantom polymer network gel
        extraction procedure, corresponding (symmetric) sparse neighbor
        naive chain segment number array of the cross-linked
        polydisperse end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure.

    """
    # Bridge center node evaluation
    bridge_center_node_elim = False
    for center_node in range(en):
        # Node is connected to at least one other node
        if np.count_nonzero(sparse_nghbr_arr[center_node]) > 0:
            # Gather neighbor nodes
            nghbr_nodes = (
                sparse_nghbr_arr[center_node, np.nonzero(sparse_nghbr_arr[center_node])[0]]
            )
            # Avoid primary loop chains (which will be addressed
            # separately)
            nghbr_nodes = nghbr_nodes[nghbr_nodes!=center_node+1]
            # A node that is connected to 2 distinctly different nodes
            # is a bridge center node. Since all multichains have been
            # eliminated before, and primary loop chains have been
            # avoided, then if a node here has 2 connection sites
            # filled, those two connections are necessarily with two
            # distinctly different nodes.
            if np.size(nghbr_nodes) == 2:
                # Identify the two neighbor nodes as the left node and
                # right node, connected to the bridge center node
                left_node, right_node = int(nghbr_nodes[0]), int(nghbr_nodes[1])
                # Bridge center node exists
                if left_node != right_node:
                    bridge_center_node_elim = True
                    # Gather neighbor node indices
                    left_node_k_indx, right_node_k_indx = (
                        np.where(sparse_nghbr_arr[center_node] == left_node)[0][0],
                        np.where(sparse_nghbr_arr[center_node] == right_node)[0][0]
                    )
                    nghbr_node_k_indcs = np.asarray(
                        [left_node_k_indx, right_node_k_indx],
                        dtype=int)
                    # Use the series spring model to calculate (1) the
                    # effective/equivalent chain end-to-end vector array
                    # (from left node to right node), (2) the
                    # effective/equivalent chain segment number in the
                    # effective/equivalent chain, noting that the chain
                    # segment number is a measure of spring compliance,
                    # and (3) the naive chain segment number in the
                    # effective/equivalent chain
                    r_chn = np.sum(
                        sparse_nghbr_r_chns_arr[center_node, nghbr_node_k_indcs],
                        axis=0)
                    n_chn = np.sum(
                        sparse_nghbr_n_chns_arr[center_node, nghbr_node_k_indcs])
                    naive_n_chn = np.sum(
                        sparse_nghbr_n_chns_arr[center_node, nghbr_node_k_indcs])
                    # Eliminate the bridge center node
                    sparse_nghbr_arr[center_node, nghbr_node_k_indcs] = 0
                    sparse_nghbr_r_chns_arr[center_node, nghbr_node_k_indcs] = 0.
                    sparse_nghbr_n_chns_arr[center_node, nghbr_node_k_indcs] = 0.
                    naive_sparse_nghbr_n_chns_arr[center_node, nghbr_node_k_indcs] = (
                        0.
                    )
                    # Sort the bridge center node row of the sparse
                    # neighbor array and the sparse neighbor chain
                    # segment number arrays
                    sort_indcs = np.argsort(sparse_nghbr_arr[center_node])
                    sparse_nghbr_arr[center_node] = (
                        sparse_nghbr_arr[center_node, sort_indcs]
                    )
                    sparse_nghbr_r_chns_arr[center_node] = (
                        sparse_nghbr_r_chns_arr[center_node, sort_indcs]
                    )
                    sparse_nghbr_n_chns_arr[center_node] = (
                        sparse_nghbr_n_chns_arr[center_node, sort_indcs]
                    )
                    naive_sparse_nghbr_n_chns_arr[center_node] = (
                        naive_sparse_nghbr_n_chns_arr[center_node, sort_indcs]
                    )
                    # Consolidate the two bridge center series chains
                    # into one single effective/equivalent chain
                    sparse_nghbr_center_node = center_node + 1
                    # Consolidate first from the left node to the right
                    # node, and sort the consolidated bridge center node
                    # rows of the sparse neighbor array and the sparse
                    # neighbor chain segment number arrays.
                    sparse_nghbr_left_node = left_node - 1
                    sparse_nghbr_right_node = right_node
                    center_node_k_indx = (
                        np.where(sparse_nghbr_arr[sparse_nghbr_left_node] == sparse_nghbr_center_node)[0][0]
                    )
                    sparse_nghbr_arr[sparse_nghbr_left_node, center_node_k_indx] = (
                        sparse_nghbr_right_node
                    )
                    sparse_nghbr_r_chns_arr[sparse_nghbr_left_node, center_node_k_indx] = (
                        r_chn
                    )
                    sparse_nghbr_n_chns_arr[sparse_nghbr_left_node, center_node_k_indx] = (
                        n_chn
                    )
                    naive_sparse_nghbr_n_chns_arr[sparse_nghbr_left_node, center_node_k_indx] = (
                        naive_n_chn
                    )
                    sort_indcs = np.argsort(
                        sparse_nghbr_arr[sparse_nghbr_left_node])
                    sparse_nghbr_arr[sparse_nghbr_left_node] = (
                        sparse_nghbr_arr[sparse_nghbr_left_node, sort_indcs]
                    )
                    sparse_nghbr_r_chns_arr[sparse_nghbr_left_node] = (
                        sparse_nghbr_r_chns_arr[sparse_nghbr_left_node, sort_indcs]
                    )
                    sparse_nghbr_n_chns_arr[sparse_nghbr_left_node] = (
                        sparse_nghbr_n_chns_arr[sparse_nghbr_left_node, sort_indcs]
                    )
                    naive_sparse_nghbr_n_chns_arr[sparse_nghbr_left_node] = (
                        naive_sparse_nghbr_n_chns_arr[sparse_nghbr_left_node, sort_indcs]
                    )
                    # In a symmetrically duplicate fashion, consolidate
                    # next from the right node to the left node, and
                    # sort the consolidated bridge center node rows of
                    # the sparse neighbor array and the sparse neighbor
                    # chain segment number arrays. Antisymmetry of the
                    # chain end-to-end vector array is enforced.
                    sparse_nghbr_left_node = left_node
                    sparse_nghbr_right_node = right_node - 1
                    center_node_k_indx = (
                        np.where(sparse_nghbr_arr[sparse_nghbr_right_node] == sparse_nghbr_center_node)[0][0]
                    )
                    sparse_nghbr_arr[sparse_nghbr_right_node, center_node_k_indx] = (
                        sparse_nghbr_left_node
                    )
                    sparse_nghbr_r_chns_arr[sparse_nghbr_right_node, center_node_k_indx] = (
                        -r_chn
                    )
                    sparse_nghbr_n_chns_arr[sparse_nghbr_right_node, center_node_k_indx] = (
                        n_chn
                    )
                    naive_sparse_nghbr_n_chns_arr[sparse_nghbr_right_node, center_node_k_indx] = (
                        naive_n_chn
                    )
                    sort_indcs = np.argsort(
                        sparse_nghbr_arr[sparse_nghbr_right_node])
                    sparse_nghbr_arr[sparse_nghbr_right_node] = (
                        sparse_nghbr_arr[sparse_nghbr_right_node, sort_indcs]
                    )
                    sparse_nghbr_r_chns_arr[sparse_nghbr_right_node] = (
                        sparse_nghbr_r_chns_arr[sparse_nghbr_right_node, sort_indcs]
                    )
                    sparse_nghbr_n_chns_arr[sparse_nghbr_right_node] = (
                        sparse_nghbr_n_chns_arr[sparse_nghbr_right_node, sort_indcs]
                    )
                    naive_sparse_nghbr_n_chns_arr[sparse_nghbr_right_node] = (
                        naive_sparse_nghbr_n_chns_arr[sparse_nghbr_right_node, sort_indcs]
                    )
                    # Count bridge center node network feature
                    num_bridge_center_nodes += 1
                    break
    return (
        bridge_center_node_elim, num_bridge_center_nodes, sparse_nghbr_arr,
        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
        naive_sparse_nghbr_n_chns_arr
    )

def elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_dangling_node_eval(
        en: int,
        num_dangling_nodes: int,
        sparse_nghbr_arr: npt.NDArray[np.int64],
        sparse_nghbr_r_chns_arr: npt.NDArray[np.float64],
        sparse_nghbr_n_chns_arr: npt.NDArray[np.float64],
        naive_sparse_nghbr_n_chns_arr: npt.NDArray[np.float64]) -> tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Dangling node evaluation subroutine for the elastically-effective
    cross-linked polydisperse end-linked phantom polymer network gel
    extraction procedure.

    This function evaluates all of the nodes in a cross-linked
    polydisperse end-linked phantom polymer network gel to determine if
    a given node is a dangling node. If so, the dangling node is
    eliminated. Polymer chain segments are denoted as type 1, and
    crosslinkers are denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        num_dangling_nodes (int): Number of dangling nodes that have been encountered in the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_arr (npt.NDArray[np.int64]): Symmetric sparse neighbor array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_r_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain end-to-end vector array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        naive_sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor naive chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
    
    Returns:
        tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        Boolean flag indicating if a dangling node was encountered and
        eliminated, number of dangling nodes that have been encountered
        in the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        symmetric sparse neighbor array of the cross-linked polydisperse
        end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure, corresponding
        (symmetric) sparse neighbor chain end-to-end vector array of the
        cross-linked polydisperse end-linked phantom polymer network
        undergoing the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        corresponding (symmetric) sparse neighbor chain segment number
        array of the cross-linked polydisperse end-linked phantom
        polymer network undergoing the elastically-effective
        cross-linked polydisperse end-linked phantom polymer network gel
        extraction procedure, corresponding (symmetric) sparse neighbor
        naive chain segment number array of the cross-linked
        polydisperse end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure.

    """
    # Dangling node evaluation
    dangling_node_elim = False
    for dangling_node in range(en):
        # Node is connected to at least one other node
        if np.count_nonzero(sparse_nghbr_arr[dangling_node]) > 0:
            # Gather neighbor nodes
            nghbr_nodes = (
                sparse_nghbr_arr[dangling_node, np.nonzero(sparse_nghbr_arr[dangling_node])[0]]
            )
            # Avoid primary loop chains (which will be addressed
            # separately)
            nghbr_nodes = nghbr_nodes[nghbr_nodes!=dangling_node+1]
            # Dangling node is connected to only 1 other node; dangling
            # node exists
            if np.size(nghbr_nodes) == 1:
                dangling_node_elim = True
                # Identify the root node connected to the dangling node
                root_node = nghbr_nodes[0]
                # Eliminate the dangling chain from the dangling node to
                # the root node, and sort the resulting dangling node
                # row of the sparse neighbor array and the sparse
                # neighbor chain segment number arrays
                root_node_k_indx = (
                    np.where(sparse_nghbr_arr[dangling_node] == root_node)[0][0]
                )
                sparse_nghbr_arr[dangling_node, root_node_k_indx] = 0
                sparse_nghbr_r_chns_arr[dangling_node, root_node_k_indx] = 0.
                sparse_nghbr_n_chns_arr[dangling_node, root_node_k_indx] = 0.
                naive_sparse_nghbr_n_chns_arr[dangling_node, root_node_k_indx] = (
                    0.
                )
                sort_indcs = np.argsort(sparse_nghbr_arr[dangling_node])
                sparse_nghbr_arr[dangling_node] = (
                    sparse_nghbr_arr[dangling_node, sort_indcs]
                )
                sparse_nghbr_r_chns_arr[dangling_node] = (
                    sparse_nghbr_r_chns_arr[dangling_node, sort_indcs]
                )
                sparse_nghbr_n_chns_arr[dangling_node] = (
                    sparse_nghbr_n_chns_arr[dangling_node, sort_indcs]
                )
                naive_sparse_nghbr_n_chns_arr[dangling_node] = (
                    naive_sparse_nghbr_n_chns_arr[dangling_node, sort_indcs]
                )
                # In a symmetrically duplicate fashion, eliminate the
                # dangling chain from the root node to the dangling
                # node, and sort the resulting root node row of the
                # sparse neighbor array and the sparse neighbor chain
                # segment number arrays
                symmtrc_root_node, symmtrc_dangling_node = (
                    root_node - 1, dangling_node + 1
                )
                symmtrc_dangling_node_k_indx = (
                    np.where(sparse_nghbr_arr[symmtrc_root_node] == symmtrc_dangling_node)[0][0]
                )
                sparse_nghbr_arr[symmtrc_root_node, symmtrc_dangling_node_k_indx] = (
                    0
                )
                sparse_nghbr_r_chns_arr[symmtrc_root_node, symmtrc_dangling_node_k_indx] = (
                    0.
                )
                sparse_nghbr_n_chns_arr[symmtrc_root_node, symmtrc_dangling_node_k_indx] = (
                    0.
                )
                naive_sparse_nghbr_n_chns_arr[symmtrc_root_node, symmtrc_dangling_node_k_indx] = (
                    0.
                )
                sort_indcs = np.argsort(sparse_nghbr_arr[symmtrc_root_node])
                sparse_nghbr_arr[symmtrc_root_node] = (
                    sparse_nghbr_arr[symmtrc_root_node, sort_indcs]
                )
                sparse_nghbr_r_chns_arr[symmtrc_root_node] = (
                    sparse_nghbr_r_chns_arr[symmtrc_root_node, sort_indcs]
                )
                sparse_nghbr_n_chns_arr[symmtrc_root_node] = (
                    sparse_nghbr_n_chns_arr[symmtrc_root_node, sort_indcs]
                )
                naive_sparse_nghbr_n_chns_arr[symmtrc_root_node] = (
                    naive_sparse_nghbr_n_chns_arr[symmtrc_root_node, sort_indcs]
                )
                # Count dangling node network feature
                num_dangling_nodes += 1
                break
    return (
        dangling_node_elim, num_dangling_nodes, sparse_nghbr_arr,
        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
        naive_sparse_nghbr_n_chns_arr
    )

def elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_primary_loop_eval(
        en: int,
        num_primary_loops: int,
        sparse_nghbr_arr: npt.NDArray[np.int64],
        sparse_nghbr_r_chns_arr: npt.NDArray[np.float64],
        sparse_nghbr_n_chns_arr: npt.NDArray[np.float64],
        naive_sparse_nghbr_n_chns_arr: npt.NDArray[np.float64]) -> tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Primary loop evaluation subroutine for the elastically-effective
    cross-linked polydisperse end-linked phantom polymer network gel
    extraction procedure.

    This function evaluates all of the nodes in a cross-linked
    polydisperse end-linked phantom polymer network gel to determine if
    a given node is connected to a primary loop. If so, the primary loop
    is eliminated. Polymer chain segments are denoted as type 1, and
    crosslinkers are denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        num_dangling_nodes (int): Number of primary loops that have been encountered in the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_arr (npt.NDArray[np.int64]): Symmetric sparse neighbor array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_r_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain end-to-end vector array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
        naive_sparse_nghbr_n_chns_arr (npt.NDArray[np.float64]): Corresponding (symmetric) sparse neighbor naive chain segment number array of the cross-linked polydisperse end-linked phantom polymer network undergoing the elastically-effective cross-linked polydisperse end-linked phantom polymer network gel extraction procedure.
    
    Returns:
        tuple[bool, int, npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        Boolean flag indicating if a primary loop was encountered and
        eliminated, number of primary loops that have been encountered
        in the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        symmetric sparse neighbor array of the cross-linked polydisperse
        end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure, corresponding
        (symmetric) sparse neighbor chain end-to-end vector array of the
        cross-linked polydisperse end-linked phantom polymer network
        undergoing the elastically-effective cross-linked polydisperse
        end-linked phantom polymer network gel extraction procedure,
        corresponding (symmetric) sparse neighbor chain segment number
        array of the cross-linked polydisperse end-linked phantom
        polymer network undergoing the elastically-effective
        cross-linked polydisperse end-linked phantom polymer network gel
        extraction procedure, corresponding (symmetric) sparse neighbor
        naive chain segment number array of the cross-linked
        polydisperse end-linked phantom polymer network undergoing the
        elastically-effective cross-linked polydisperse end-linked
        phantom polymer network gel extraction procedure.

    """
    # Primary loop evaluation
    primary_loop_elim = False
    for node in range(en):
        # Node is connected to at least one other node
        if np.count_nonzero(sparse_nghbr_arr[node]) > 0:
            # Gather indices of connection sites occupied by primary
            # loops
            primary_loop_k_indcs = np.where(sparse_nghbr_arr[node]==node+1)[0]
            num_primary_loop_k_indcs = np.size(primary_loop_k_indcs)
            # Primary loop(s) exists
            if num_primary_loop_k_indcs > 0:
                # Assert that there is at least one primary loop at
                # hand, where each primary loop occupies two connection
                # sites
                assert (
                    num_primary_loop_k_indcs >= 2
                    and num_primary_loop_k_indcs % 2 == 0
                )
                primary_loop_elim = True
                # Eliminate primary loop(s), and sort the node row of
                # the sparse neighbor array and the sparse neighbor
                # chain segment number arrays
                sparse_nghbr_arr[node, primary_loop_k_indcs] = 0
                sparse_nghbr_r_chns_arr[node, primary_loop_k_indcs] = 0.
                sparse_nghbr_n_chns_arr[node, primary_loop_k_indcs] = 0.
                naive_sparse_nghbr_n_chns_arr[node, primary_loop_k_indcs] = 0.
                sort_indcs = np.argsort(sparse_nghbr_arr[node])
                sparse_nghbr_arr[node] = sparse_nghbr_arr[node, sort_indcs]
                sparse_nghbr_r_chns_arr[node] = (
                    sparse_nghbr_r_chns_arr[node, sort_indcs]
                )
                sparse_nghbr_n_chns_arr[node] = (
                    sparse_nghbr_n_chns_arr[node, sort_indcs]
                )
                naive_sparse_nghbr_n_chns_arr[node] = (
                    naive_sparse_nghbr_n_chns_arr[node, sort_indcs]
                )
                # Count primary loop network feature
                num_primary_loops += 1
                break
    return (
        primary_loop_elim, num_primary_loops, sparse_nghbr_arr,
        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
        naive_sparse_nghbr_n_chns_arr
    )

def load_bearing_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
        en: int,
        k_max: int,
        core_nodes_type: npt.NDArray[np.int64],
        conn_chns_gel: npt.NDArray[np.int64],
        r_chns_gel: npt.NDArray[np.float64],
        n_chns_gel: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int]:
    """Load-bearing cross-linked polydisperse end-linked phantom polymer
    network gel extraction procedure.

    This function extracts the load-bearing component of a cross-linked
    polydisperse end-linked phantom polymer network gel. Polymer chain
    segments are denoted as type 1, and crosslinkers are denoted as type
    2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        k_max (int): Maximum node degree/functionality.
        core_nodes_type: (npt.NDArray[np.int64]): 1D array with en int entries of the type of each node in the phantom polymer network.
        conn_chns_gel: (npt.NDArray[np.int64]): 2D array with (em, 2) int entries corresponding to the as-provided phantom polymer network gel chains/edges array.
        r_chns: (npt.NDArray[np.float64]): 2D array with (em, 3) float entries of the as-provided phantom polymer network gel chain end-to-end vector components.
        n_chns_gel: (npt.NDArray[np.float64]): 1D array with em float entries of the number of chain segments in each as-provided phantom polymer network gel chain.
    
    Returns:
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int, int, int]:
        2D array with (em_lb_gel, 2) int entries corresponding to the
        chains/edges array of the load-bearing phantom polymer network
        gel, 2D array with (em_lb_gel, 3) float entries of the
        end-to-end vector components of each chain in the load-bearing
        phantom polymer network gel, 1D array with em_lb_gel float
        entries of the effective/equivalent number of chain segments in
        each chain of the load-bearing phantom polymer network gel, 1D
        array with em_lb_gel float entries of the naive number of chain
        segments in each chain of the load-bearing phantom polymer
        network gel, the number of cross-linkers in the load-bearing
        phantom polymer network gel, the number of polymer chains in the
        load-bearing phantom polymer network gel, the number of
        effective/equivalent polymer chain segments in the load-bearing
        phantom polymer network gel, the total number of polymer chain
        segments in the load-bearing phantom polymer network gel, the
        number of dangling nodes in the as-provided phantom polymer
        network gel, and the number of primary loops in the as-provided
        phantom polymer network gel.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Initialize network feature counters
    num_dangling_nodes = 0
    num_primary_loops = 0
    
    # Gather symmetric sparse neighbor array, symmetric sparse neighbor
    # chain end-to-end vector array, and symmetric sparse neighbor chain
    # segment number array representing the cross-linked polydisperse
    # end-linked phantom polymer network gel
    sparse_nghbr_arr, sparse_nghbr_r_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=r_chns_gel, symmtry=True, antisymmtry=True)
    )
    _, sparse_nghbr_n_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=n_chns_gel, symmtry=True, antisymmtry=False)
    )

    # Make a copy of the sparse neighbor chain segment number array. The
    # original array stores the effective/equivalent chain segment
    # numbers in the load-bearing cross-linked network. The copied array
    # stores the naive chain segment numbers in the load-bearing
    # cross-linked network, which will be necessary for eventually
    # calculating the total number of chain segments in the load-bearing
    # cross-linked network.
    naive_sparse_nghbr_n_chns_arr = sparse_nghbr_n_chns_arr.copy()

    # Load-bearing cross-linked polydisperse end-linked phantom polymer
    # network gel extraction procedure
    while True:
        # Dangling node evaluation
        (dangling_node_elim, num_dangling_nodes, sparse_nghbr_arr,
         sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
         naive_sparse_nghbr_n_chns_arr) = (
            elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_dangling_node_eval(
                en, num_dangling_nodes, sparse_nghbr_arr,
                sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                naive_sparse_nghbr_n_chns_arr)
        )
        if dangling_node_elim: continue
        else:
            # Primary loop evaluation
            (primary_loop_elim, num_primary_loops, sparse_nghbr_arr,
             sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
             naive_sparse_nghbr_n_chns_arr) = (
                elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_primary_loop_eval(
                    en, num_primary_loops, sparse_nghbr_arr,
                    sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                    naive_sparse_nghbr_n_chns_arr)
            )
            if primary_loop_elim: continue
            # Load-bearing cross-linked polydisperse end-linked phantom
            # polymer network extraction procedure has finished
            else: break

    # Gather chains array, chain end-to-end vector array,
    # effective/equivalent chain segment numbers array, and naive chain
    # segment numbers array of the load-bearing cross-linked
    # polydisperse end-linked phantom polymer network gel
    conn_chns_lb_gel, r_chns_lb_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_r_chns_arr)
    )
    _, n_chns_lb_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_n_chns_arr)
    )
    _, naive_n_chns_lb_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=naive_sparse_nghbr_n_chns_arr)
    )
    
    # Gather the number of load-bearing cross-linkers, number of
    # load-bearing chains, number of effective/equivalent load-bearing
    # chain segments, and total number of load-bearing chain segments in
    # the load-bearing cross-linked polydisperse end-linked phantom
    # polymer network gel
    en_lb_gel = int(
        np.count_nonzero(core_nodes_type[np.unique(conn_chns_lb_gel)]==clnkr_type))
    em_lb_gel = np.shape(conn_chns_lb_gel)[0]
    en_n_lb_gel = np.sum(n_chns_lb_gel)
    en_n_tot_lb_gel = np.sum(naive_n_chns_lb_gel)
    
    return (
        conn_chns_lb_gel, r_chns_lb_gel, n_chns_lb_gel, naive_n_chns_lb_gel,
        en_lb_gel, em_lb_gel, en_n_lb_gel, en_n_tot_lb_gel, num_dangling_nodes,
        num_primary_loops
    )

def yasuda_morita_elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
        en: int,
        k_max: int,
        core_nodes_type: npt.NDArray[np.int64],
        conn_chns_gel: npt.NDArray[np.int64],
        r_chns_gel: npt.NDArray[np.float64],
        n_chns_gel: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int, int, int]:
    """Yasuda-Morita elastically-effective cross-linked polydisperse
    end-linked phantom polymer network gel extraction procedure.

    This function extracts the Yasuda-Morita elastically-effective
    component of a cross-linked polydisperse end-linked phantom polymer
    network gel. Polymer chain segments are denoted as type 1, and
    crosslinkers are denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        k_max (int): Maximum node degree/functionality.
        core_nodes_type: (npt.NDArray[np.int64]): 1D array with en int entries of the type of each node in the phantom polymer network.
        conn_chns_gel: (npt.NDArray[np.int64]): 2D array with (em, 2) int entries corresponding to the as-provided phantom polymer network gel chains/edges array.
        r_chns: (npt.NDArray[np.float64]): 2D array with (em, 3) float entries of the as-provided phantom polymer network gel chain end-to-end vector components.
        n_chns_gel: (npt.NDArray[np.float64]): 1D array with em float entries of the number of chain segments in each as-provided phantom polymer network gel chain.
    
    Returns:
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int, int]:
        2D array with (em_ymee_gel, 2) int entries corresponding to the
        chains/edges array of the Yasuda-Morita elastically-effective
        phantom polymer network gel, 2D array with (em_ymee_gel, 3)
        float entries of the end-to-end vector components of each chain
        in the Yasuda-Morita elastically-effective phantom polymer
        network gel, 1D array with em_ymee_gel float entries of the
        effective/equivalent number of chain segments in each chain of
        the Yasuda-Morita elastically-effective phantom polymer network
        gel, 1D array with em_ymee_gel float entries of the naive number
        of chain segments in each chain of the Yasuda-Morita
        elastically-effective phantom polymer network gel, the number of
        cross-linkers in the Yasuda-Morita elastically-effective phantom
        polymer network gel, the number of polymer chains in the
        Yasuda-Morita elastically-effective phantom polymer network gel,
        the number of effective/equivalent polymer chain segments in the
        Yasuda-Morita elastically-effective phantom polymer network gel,
        the total number of polymer chain segments in the Yasuda-Morita
        elastically-effective phantom polymer network gel, the number of
        bridge center nodes in the as-provided phantom polymer network
        gel, the number of dangling nodes in the as-provided phantom
        polymer network gel, and the number of primary loops in the
        as-provided phantom polymer network gel.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Initialize network feature counters
    num_bridge_center_nodes = 0
    num_dangling_nodes = 0
    num_primary_loops = 0
    
    # Gather symmetric sparse neighbor array, symmetric sparse neighbor
    # chain end-to-end vector array, and symmetric sparse neighbor chain
    # segment number array representing the cross-linked polydisperse
    # end-linked phantom polymer network gel
    sparse_nghbr_arr, sparse_nghbr_r_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=r_chns_gel, symmtry=True, antisymmtry=True)
    )
    _, sparse_nghbr_n_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=n_chns_gel, symmtry=True, antisymmtry=False)
    )

    # Make a copy of the sparse neighbor chain segment number array. The
    # original array stores the effective/equivalent chain segment
    # numbers in the Yasuda-Morita elastically-effective cross-linked
    # network. The copied array stores the naive chain segment numbers
    # in the Yasuda-Morita elastically-effective cross-linked network,
    # which will be necessary for eventually calculating the total
    # number of chain segments in the Yasuda-Morita
    # elastically-effective cross-linked network.
    naive_sparse_nghbr_n_chns_arr = sparse_nghbr_n_chns_arr.copy()

    # Yasuda-Morita elastically-effective cross-linked polydisperse
    # end-linked phantom polymer network gel extraction procedure
    while True:
        # Bridge center node evaluation
        (bridge_center_node_elim, num_bridge_center_nodes, sparse_nghbr_arr,
         sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
         naive_sparse_nghbr_n_chns_arr) = (
            elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_bridge_center_node_eval(
                en, num_bridge_center_nodes, sparse_nghbr_arr,
                sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                naive_sparse_nghbr_n_chns_arr)
        )
        if bridge_center_node_elim: continue
        else:
            # Dangling node evaluation
            (dangling_node_elim, num_dangling_nodes, sparse_nghbr_arr,
             sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
             naive_sparse_nghbr_n_chns_arr) = (
                elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_dangling_node_eval(
                    en, num_dangling_nodes, sparse_nghbr_arr,
                    sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                    naive_sparse_nghbr_n_chns_arr)
            )
            if dangling_node_elim: continue
            else:
                # Primary loop evaluation
                (primary_loop_elim, num_primary_loops, sparse_nghbr_arr,
                 sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                 naive_sparse_nghbr_n_chns_arr) = (
                    elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_primary_loop_eval(
                        en, num_primary_loops, sparse_nghbr_arr,
                        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                        naive_sparse_nghbr_n_chns_arr)
                )
                if primary_loop_elim: continue
                # Yasuda-Morita elastically-effective cross-linked polydisperse
                # end-linked phantom polymer network extraction
                # procedure has finished
                else: break

    # Gather chains array, chain end-to-end vector array,
    # effective/equivalent chain segment numbers array, and naive chain
    # segment numbers array of the Yasuda-Morita elastically-effective
    # cross-linked polydisperse end-linked phantom polymer network gel
    conn_chns_ymee_gel, r_chns_ymee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_r_chns_arr)
    )
    _, n_chns_ymee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_n_chns_arr)
    )
    _, naive_n_chns_ymee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=naive_sparse_nghbr_n_chns_arr)
    )
    
    # Gather the number of Yasuda-Morita elastically-effective
    # cross-linkers, number of Yasuda-Morita elastically-effective
    # chains, number of effective/equivalent Yasuda-Morita
    # elastically-effective chain segments, and total number of
    # Yasuda-Morita elastically-effective chain segments in the
    # Yasuda-Morita elastically-effective cross-linked polydisperse
    # end-linked phantom polymer network gel
    en_ymee_gel = int(
        np.count_nonzero(core_nodes_type[np.unique(conn_chns_ymee_gel)]==clnkr_type))
    em_ymee_gel = np.shape(conn_chns_ymee_gel)[0]
    en_n_ymee_gel = np.sum(n_chns_ymee_gel)
    en_n_tot_ymee_gel = np.sum(naive_n_chns_ymee_gel)
    
    return (
        conn_chns_ymee_gel, r_chns_ymee_gel, n_chns_ymee_gel, naive_n_chns_ymee_gel,
        en_ymee_gel, em_ymee_gel, en_n_ymee_gel, en_n_tot_ymee_gel,
        num_bridge_center_nodes, num_dangling_nodes, num_primary_loops
    )

def elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
        en: int,
        k_max: int,
        core_nodes_type: npt.NDArray[np.int64],
        conn_chns_gel: npt.NDArray[np.int64],
        r_chns_gel: npt.NDArray[np.float64],
        n_chns_gel: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int, int, int]:
    """Elastically-effective cross-linked polydisperse end-linked
    phantom polymer network gel extraction procedure.

    This function extracts the elastically-effective component of a
    cross-linked polydisperse end-linked phantom polymer network gel.
    Polymer chain segments are denoted as type 1, and crosslinkers are
    denoted as type 2.

    Args:
        en (int): Number of nodes in the cross-linked polydisperse end-linked phantom polymer network.
        k_max (int): Maximum node degree/functionality.
        core_nodes_type: (npt.NDArray[np.int64]): 1D array with en int entries of the type of each node in the phantom polymer network.
        conn_chns_gel: (npt.NDArray[np.int64]): 2D array with (em, 2) int entries corresponding to the as-provided phantom polymer network gel chains/edges array.
        r_chns: (npt.NDArray[np.float64]): 2D array with (em, 3) float entries of the as-provided phantom polymer network gel chain end-to-end vector components.
        n_chns_gel: (npt.NDArray[np.float64]): 1D array with em float entries of the number of chain segments in each as-provided phantom polymer network gel chain.
    
    Returns:
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, float, float, int, int, int, int]:
        2D array with (em_ee_gel, 2) int entries corresponding to the
        chains/edges array of the elastically-effective phantom polymer
        network gel, 2D array with (em_ee_gel, 3) float entries of the
        end-to-end vector components of each chain in the
        elastically-effective phantom polymer network gel, 1D array with
        em_ee_gel float entries of the effective/equivalent number of
        chain segments in each chain of the elastically-effective
        phantom polymer network gel, 1D array with em_ee_gel float
        entries of the naive number of chain segments in each chain of
        the elastically-effective phantom polymer network gel, the
        number of cross-linkers in the elastically-effective phantom
        polymer network gel, the number of polymer chains in the
        elastically-effective phantom polymer network gel, the number of
        effective/equivalent polymer chain segments in the
        elastically-effective phantom polymer network gel, the total
        number of polymer chain segments in the elastically-effective
        phantom polymer network gel, the number of multichains in the
        as-provided phantom polymer network gel, the number of bridge
        center nodes in the as-provided phantom polymer network gel, the
        number of dangling nodes in the as-provided phantom polymer
        network gel, and the number of primary loops in the as-provided
        phantom polymer network gel.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Initialize network feature counters
    num_multichains = 0
    num_bridge_center_nodes = 0
    num_dangling_nodes = 0
    num_primary_loops = 0
    
    # Gather symmetric sparse neighbor array, symmetric sparse neighbor
    # chain end-to-end vector array, and symmetric sparse neighbor chain
    # segment number array representing the cross-linked polydisperse
    # end-linked phantom polymer network gel
    sparse_nghbr_arr, sparse_nghbr_r_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=r_chns_gel, symmtry=True, antisymmtry=True)
    )
    _, sparse_nghbr_n_chns_arr = (
        edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
            en, k_max, conn_chns_gel, binary_edges_type=None,
            edges_attr=n_chns_gel, symmtry=True, antisymmtry=False)
    )

    # Make a copy of the sparse neighbor chain segment number array. The
    # original array stores the effective/equivalent chain segment
    # numbers in the elastically-effective cross-linked network. The
    # copied array stores the naive chain segment numbers in the
    # elastically-effective cross-linked network, which will be
    # necessary for eventually calculating the total number of chain
    # segments in the elastically-effective cross-linked network.
    naive_sparse_nghbr_n_chns_arr = sparse_nghbr_n_chns_arr.copy()

    # Elastically-effective cross-linked polydisperse end-linked phantom
    # polymer network gel extraction procedure
    while True:
        # Multichain evaluation
        (multichain_cnvrsn, num_multichains, sparse_nghbr_arr,
         sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
         naive_sparse_nghbr_n_chns_arr) = (
            elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_multichain_eval(
                en, num_multichains, sparse_nghbr_arr, sparse_nghbr_r_chns_arr,
                sparse_nghbr_n_chns_arr, naive_sparse_nghbr_n_chns_arr)
        )
        if multichain_cnvrsn: continue
        else:
            # Bridge center node evaluation
            (bridge_center_node_elim, num_bridge_center_nodes, sparse_nghbr_arr,
             sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
             naive_sparse_nghbr_n_chns_arr) = (
                elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_bridge_center_node_eval(
                    en, num_bridge_center_nodes, sparse_nghbr_arr,
                    sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                    naive_sparse_nghbr_n_chns_arr)
            )
            if bridge_center_node_elim: continue
            else:
                # Dangling node evaluation
                (dangling_node_elim, num_dangling_nodes, sparse_nghbr_arr,
                 sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                 naive_sparse_nghbr_n_chns_arr) = (
                    elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_dangling_node_eval(
                        en, num_dangling_nodes, sparse_nghbr_arr,
                        sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                        naive_sparse_nghbr_n_chns_arr)
                )
                if dangling_node_elim: continue
                else:
                    # Primary loop evaluation
                    (primary_loop_elim, num_primary_loops, sparse_nghbr_arr,
                     sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                     naive_sparse_nghbr_n_chns_arr) = (
                        elastically_effective_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel_primary_loop_eval(
                            en, num_primary_loops, sparse_nghbr_arr,
                            sparse_nghbr_r_chns_arr, sparse_nghbr_n_chns_arr,
                            naive_sparse_nghbr_n_chns_arr)
                    )
                    if primary_loop_elim: continue
                    # Elastically-effective cross-linked polydisperse
                    # end-linked phantom polymer network extraction
                    # procedure has finished
                    else: break

    # Gather chains array, chain end-to-end vector array,
    # effective/equivalent chain segment numbers array, and naive chain
    # segment numbers array of the elastically-effective cross-linked
    # polydisperse end-linked phantom polymer network gel
    conn_chns_ee_gel, r_chns_ee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_r_chns_arr)
    )
    _, n_chns_ee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=sparse_nghbr_n_chns_arr)
    )
    _, naive_n_chns_ee_gel = (
        sparse_nghbr_arr_and_sparse_nghbr_attr_arr_to_edges_and_edges_attr(
            sparse_nghbr_arr, return_binary_edges_type=False,
            sparse_nghbr_attr_arr=naive_sparse_nghbr_n_chns_arr)
    )
    
    # Gather the number of elastically-effective cross-linkers, number
    # of elastically-effective chains, number of effective/equivalent
    # elastically-effective chain segments, and total number of
    # elastically-effective chain segments in the elastically-effective
    # cross-linked polydisperse end-linked phantom polymer network gel
    en_ee_gel = int(
        np.count_nonzero(core_nodes_type[np.unique(conn_chns_ee_gel)]==clnkr_type))
    em_ee_gel = np.shape(conn_chns_ee_gel)[0]
    en_n_ee_gel = np.sum(n_chns_ee_gel)
    en_n_tot_ee_gel = np.sum(naive_n_chns_ee_gel)
    
    return (
        conn_chns_ee_gel, r_chns_ee_gel, n_chns_ee_gel, naive_n_chns_ee_gel,
        en_ee_gel, em_ee_gel, en_n_ee_gel, en_n_tot_ee_gel, num_multichains,
        num_bridge_center_nodes, num_dangling_nodes, num_primary_loops
    )

def predict_xi_from_cnvrsn_for_crosslinked_polydisperse_end_linked_polymer_network(
        chi: float,
        cnvrsn: float,
        cnvrsn_param: str,
        universe: Universe) -> float:
    """Predict the expected extent of the cross-linking reaction with
    respect to a provided reaction conversion parameter and a provided
    cross-linked polydisperse end-linked polymer network universe using
    Miller-Macosko theory.

    This function predicts the expected extent of the cross-linking
    reaction with respect to a provided reaction conversion parameter
    and a provided cross-linked polydisperse end-linked polymer network
    universe using Miller-Macosko theory.

    Args:
        chi (float): Stoichiometric imbalance between the number of cross-linker sites and the number of chain ends.
        cnvrsn (float): Conversion parameter; either the extent of the cross-linking reaction, the gel/network fraction, or the soluble fraction.
        cnvrsn_param (str): String indicating the identity of the conversion parameter; either the extent of the cross-linking reaction ("xi"), the gel/network fraction ("gel_frac"), or the soluble fraction ("sol_frac").
        universe (Universe): Cross-linked polydisperse end-linked polymer network universe. Importantly, it is assumed that the cross-linked polydisperse end-linked polymer network universe was synthesized with the exact same stoichiometric imbalance and conversion parameter as provided to this function.
    
    Returns:
        float: Expected extent of the cross-linking reaction.

    """
    # Establish chemical cross-linkers as type 2
    clnkr_type = 2

    # Return the expected extent of the cross-linking reaction if given
    # straight away
    if cnvrsn_param == "xi": return cnvrsn
    
    # Otherwise, predict the expected extent of the cross-linking
    # reaction
    else:
        # Calculate the soluble fraction
        if cnvrsn_param == "gel_frac": sol_frac = 1. - cnvrsn
        elif cnvrsn_param == "sol_frac": sol_frac = cnvrsn
        else:
            error_str = (
                "The specified conversion parameter must be either the "
                + "extent of polymerization (i.e., cross-linker "
                + "conversion), ''xi'', the gel/network fraction, "
                + "''gel_frac'', or the soluble fraction, ''sol_frac''."
            )
            raise ValueError(error_str)
        
        # Return the predicted the expected extent of the cross-linking
        # reaction
        return (
            predict_p_from_w_sol(
                sol_frac, network=universe, crosslinker_type=clnkr_type,
                functionality_per_type=universe.determine_functionality_per_type(),
                weight_fractions=universe.compute_weight_fractions(), r=chi,
                b2=1.)
        )