# ===========================================================
# PACKAGES
# ===========================================================
import leidenalg as la
from igraph import VertexClustering

from time import time
from igraph import Graph
from csv import writer


# ===========================================================
# FUNCTIONS
# ===========================================================

def export_dictionary(dictionary, file_path):
    with open(file_path, 'a', newline = '') as datos:
        almacenar = writer(datos)
        almacenar.writerow(dictionary.values())


def leiden_algorithm(
        g: Graph,
        seed: int = 1,
        verbose = False):
    """
    Run the Leiden community detection algorithm on a graph.
    
    Parameters
    ----------
    g : igraph.Graph
        Input-output network.
    seed : int, optional
        Random seed for reproducibility. Default is 1.
    verbose : Boolean
        If True, prints time execution.
        Default is False.
    
    Returns
    -------
    tuple
        - partition : leidenalg.VertexPartition
            Community structure found by the Leiden algorithm.
        - t_final : float
            Execution time in seconds.
    """
    initial = g.vs.indices 

    if verbose:
        print(f'Calculating partition using Leiden Algorithm (seed: {seed})')
    t_initial = time()
    partition = la.find_partition(
        g,
        initial_membership=initial,
        partition_type=la.ModularityVertexPartition,
        weights='weight',
        seed=seed,
        n_iterations=-1 # Run until there is no improvement
    )
    t_final = time() - t_initial
    partition = VertexClustering(graph = g,
                                 membership = partition.membership,
                                 modularity_params={
                                     "weights": g.es["weight"],
                                     "directed": True
                                     })  
    if verbose:
        print(f"Leiden algorithm completed in {t_final:.2f} seconds.")
    return partition, t_final

def louvain_algorithm(
        g: Graph,
        initial_by: str = 'single',
        seed: int = 1,
        verbose = True):
    """
    Run the Louvain community detection algorithm on a graph.
    
    Parameters
    ----------
    g : igraph.Graph
        Input-output network.
    seed : int, optional
        Random seed for reproducibility. Default is 1.
    verbose : Boolean
        If True, prints time execution.
        Default is False.
    
    Returns
    -------
    tuple
        - partition : leidenalg.VertexPartition
            Community structure found by the Louvain algorithm.
        - t_final : float
            Execution time in seconds.
    """
    initial = g.vs.indices 
    if verbose:
        print('Calculating partition using Louvain Algorithm  (seed: {seed})')
    optimiser = la.Optimiser()
    optimiser.set_rng_seed(seed)
    t_initial = time()
    partition = la.ModularityVertexPartition(g, 
                                             initial_membership=initial,
                                             weights='weight')
    partition_agg = partition.aggregate_partition()
    it = 1
    while optimiser.move_nodes(partition_agg,
                               consider_comms=la.ALL_COMMS) > 0:
        if verbose:
            print('it ', str(it), 'Modularity: ', partition.modularity)
        partition.from_coarse_partition(partition_agg)
        partition_agg = partition_agg.aggregate_partition()
        it += 1
    t_final = time() - t_initial
    partition = VertexClustering(graph = g,
                                 membership = partition.membership,
                                 modularity_params={"weights": g.es["weight"],
                                    "directed": True})  
    if verbose:
        print(f"Louvain algorithm completed in {t_final:.2f} seconds.")
    return partition, t_final
