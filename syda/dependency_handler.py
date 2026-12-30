"""
This module contains the ForeignKeyHandler class, responsible for managing
foreign key relationships and referential integrity during the data generation
process.
"""


import networkx as nx
from typing import Dict, List, Tuple, Any, Set, Optional
from .custom_generators import GeneratorManager
from .output import load_dataframe
import pandas as pd


class ForeignKeyHandler:
    """
    Handles foreign key operations for the data generation process.
    
    This class encapsulates all operations related to foreign keys, including:
    - Applying foreign key constraints during data generation
    - Verifying referential integrity of generated data
    """
    
    def __init__(self, generator_manager: GeneratorManager):
        """
        Initialize the ForeignKeyHandler.
        
        Args:
            generator_manager: Generator manager instance for registering foreign key generators
        """
        self.generator_manager = generator_manager
    
    def apply_foreign_keys(
        self,
        schema_name: str,
        extracted_foreign_keys: Dict[str, Dict[str, Tuple[str, str]]],
        results: Dict[str, pd.DataFrame]
    ) -> None:
        """
        Apply foreign key constraints to the specified schema.
        
        This method registers appropriate generators for foreign key columns to ensure
        that foreign key relationships are maintained in the generated data.
        
        Args:
            schema_name: Name of the schema being processed
            extracted_foreign_keys: Dictionary of foreign key definitions
            results: Dictionary of dataframes with already generated data
            
        Returns:
            None
        """
        # Apply foreign key constraints if applicable
        if schema_name not in extracted_foreign_keys:
            return
            
        # Group foreign keys by parent table (excluding self-referential keys, which resolve post-generation)
        fk_by_parent = {}
        for fk_column, (parent_schema, parent_column) in extracted_foreign_keys[schema_name].items():
            if parent_schema == schema_name:
                continue
            if parent_schema not in fk_by_parent:
                fk_by_parent[parent_schema] = []
            fk_by_parent[parent_schema].append((fk_column, parent_column))
        
        # Process each parent table group
        for parent_schema, fk_list in fk_by_parent.items():
            if parent_schema in results:
                parent_df = results[parent_schema]
                
                # Multiple columns referencing the same parent table
                if len(fk_list) > 1:
                    print(f"Ensuring consistent foreign keys for {len(fk_list)} columns in {schema_name} referencing {parent_schema}")
                    
                    # Get the list of column pairs for registration
                    column_pairs = [(fk_column, parent_column) for fk_column, parent_column in fk_list]
                    
                    # Register consistent foreign key generators for these columns
                    parent_indices = list(range(len(parent_df)))
                    if not parent_indices:
                        print(f"[WARNING] No records in {parent_schema} for foreign keys in {schema_name}")
                        continue
                    
                    # Register all consistent foreign key generators at once
                    print(f"Registering consistent foreign key generators for {schema_name} -> {parent_schema}")
                    self.generator_manager._register_consistent_fk_generators(
                        schema_name=schema_name,
                        parent_schema=parent_schema,
                        parent_df=parent_df,
                        fk_list=fk_list
                    )
                else:
                    # Only one column referencing this parent table, use simple generator
                    for fk_column, parent_column in fk_list:
                        valid_values = parent_df[parent_column].tolist()
                        
                        if not valid_values:
                            print(f"[WARNING] No valid values found in {parent_schema}.{parent_column} for foreign key {schema_name}.{fk_column}")
                            continue
                        
                        # Register a simple foreign key generator
                        print(f"Registering foreign key generator for {schema_name}.{fk_column} -> {parent_schema}.{parent_column}")
                        self.generator_manager._register_simple_fk_generator(
                            schema_name=schema_name,
                            parent_schema=parent_schema,
                            parent_df=parent_df,
                            fk_column=fk_column,
                            parent_column=parent_column
                        )
            else:
                for fk_column, parent_column in fk_list:
                    print(f"[WARNING] Parent schema {parent_schema} not available for foreign key {schema_name}.{fk_column}")
    
    def verify_referential_integrity(
        self,
        results: Dict[str, pd.DataFrame],
        extracted_foreign_keys: Dict[str, Dict[str, Tuple[str, str]]],
        output_dir: Optional[str] = None,
        streamed_schemas: Optional[Set] = None,
        output_format: str = "csv",
    ) -> bool:
        """
        Verify that all foreign key relationships are valid in the generated data.

        When output_dir is set, parent tables freed from memory after being
        flushed to disk are reloaded (single FK column only) from the saved
        file so the check still runs without pulling the full table into RAM.

        Args:
            results: Dictionary of dataframes with generated data
            extracted_foreign_keys: Dictionary of foreign key definitions
            output_dir: Directory where streamed tables were written
            streamed_schemas: Set of table names that were flushed to disk
            output_format: File format used when saving ('csv' or 'json')

        Returns:
            Boolean indicating if all foreign key relationships are valid
        """
        import os
        print("\n[INFO] Verifying referential integrity:")

        streamed = streamed_schemas or set()
        all_valid = True

        # Columns already loaded from disk this call
        _disk_cache: Dict[str, pd.DataFrame] = {}

        def _column(schema: str, column: str) -> Optional[pd.DataFrame]:
            """A frame holding ``column`` of ``schema``, or None if it isn't available.

            Tables written to disk are read back from their file: the copy in
            memory may have been slimmed to a few columns, emptied, or freed.
            Reading both sides of a key from disk also keeps their types alike.
            """
            if output_dir and schema in streamed:
                cache_key = f"{schema}.{column}"
                if cache_key not in _disk_cache:
                    ext = "json" if output_format == "json" else "csv"
                    path = os.path.join(output_dir, f"{schema.lower()}.{ext}")
                    if not os.path.exists(path):
                        return None
                    try:
                        _disk_cache[cache_key] = load_dataframe(path, columns=[column])
                    except Exception as e:
                        print(f"  [WARNING] Could not reload {schema}.{column} from disk: {e}")
                        return None
                return _disk_cache[cache_key]
            if schema in results and column in results[schema].columns:
                return results[schema]
            return None

        def _key(value: Any) -> str:
            # 7, 7.0 (a column with blanks reads back as float) and "7" are the same key.
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            elif hasattr(value, "item"):
                value = value.item()
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
            return str(value)

        for schema_name, fk_dict in extracted_foreign_keys.items():
            if schema_name not in results and not (output_dir and schema_name in streamed):
                continue

            for fk_column, (parent_schema, parent_column) in fk_dict.items():
                parent_df = _column(parent_schema, parent_column)

                if parent_df is None:
                    print(f"  [WARNING] Parent schema {parent_schema} not found for {schema_name}.{fk_column}")
                    all_valid = False
                    continue

                df = _column(schema_name, fk_column)
                if df is None:
                    print(f"  [WARNING] Foreign key column {fk_column} not found in {schema_name}")
                    all_valid = False
                    continue

                fk_values = df[fk_column].dropna().unique()
                parent_values = {_key(v) for v in parent_df[parent_column].dropna().unique()}
                invalid_values = [v for v in fk_values if _key(v) not in parent_values]

                if invalid_values:
                    print(f"  [ERROR] Found {len(invalid_values)} invalid references in {schema_name}.{fk_column} to {parent_schema}.{parent_column}")
                    print(f"     Invalid values: {invalid_values[:5]}{'...' if len(invalid_values) > 5 else ''}")
                    all_valid = False
                else:
                    print(f"  [OK] All {schema_name}.{fk_column} values reference valid {parent_schema}.{parent_column}")

        return all_valid


class DependencyHandler:
    """Handles dependency resolution for related schemas."""
    
    @staticmethod
    def build_dependency_graph(
        nodes: List[str],
        dependencies: Dict[str, List[str]]
    ) -> nx.DiGraph:
        """
        Build a directed graph of dependencies.
        
        Args:
            nodes: List of node names to add to the graph
            dependencies: Dict mapping node names to their dependencies
            
        Returns:
            NetworkX DiGraph representing dependencies between nodes
        """
        # Create a directed graph
        graph = nx.DiGraph()
        
        # Add all nodes to the graph
        for node in nodes:
            graph.add_node(node)
            
        # Add dependency edges (from dependency to dependent)
        for node, deps in dependencies.items():
            if node not in graph:
                graph.add_node(node)
                
            for dep in deps:
                if dep not in graph:
                    graph.add_node(dep)
                # Add edge from dependency to dependent
                graph.add_edge(dep, node)
                
        return graph
    
    @classmethod
    def extract_dependencies(
        cls, 
        schemas: Dict, 
        schema_metadata: Dict, 
        foreign_keys: Dict, 
        schema_depends_on_schemas: Dict = {}
    ) -> Dict:
        """
        Extract all dependencies from schemas, metadata, and foreign keys.
        
        Args:
            schemas: Dictionary of schema definitions
            schema_metadata: Dictionary of schema metadata
            foreign_keys: Dictionary mapping schema names to their foreign key definitions
            
        Returns:
            Dictionary mapping schema names to lists of dependencies
        """
        all_dependencies = {schema_name: [] for schema_name in schemas.keys()}
        
        # Extract explicit dependencies from metadata
        for schema_name, metadata_dict in schema_metadata.items():
            if isinstance(metadata_dict, dict) and schema_name in schema_depends_on_schemas:
                explicit_deps = schema_depends_on_schemas[schema_name]
                if isinstance(explicit_deps, list):
                    for dep in explicit_deps:
                        if dep not in all_dependencies[schema_name]:
                            all_dependencies[schema_name].append(dep)
                elif isinstance(explicit_deps, str):
                    if explicit_deps not in all_dependencies[schema_name]:
                        all_dependencies[schema_name].append(explicit_deps)
        
        # Add foreign key dependencies (excluding self-referential keys to allow tree/hierarchical schemas)
        for schema_name, fk_columns in foreign_keys.items():
            for fk_column, (parent_schema, parent_column) in fk_columns.items():
                if parent_schema != schema_name and parent_schema not in all_dependencies[schema_name]:
                    all_dependencies[schema_name].append(parent_schema)
        
        return all_dependencies
    
    @staticmethod
    def has_cycle(dependency_graph: nx.DiGraph) -> bool:
        """
        Check if a dependency graph contains cycles.
        
        Args:
            dependency_graph: NetworkX DiGraph representing dependencies
            
        Returns:
            Boolean indicating whether the graph contains cycles
        """
        try:
            # If topological sort succeeds, there's no cycle
            list(nx.topological_sort(dependency_graph))
            return False
        except nx.NetworkXUnfeasible:
            # If topological sort fails with NetworkXUnfeasible, there's a cycle
            return True
        except Exception:
            # For any other exception, assume there might be a cycle
            return True
    
    @staticmethod
    def compute_parallel_levels(dependency_graph: nx.DiGraph) -> List[List[str]]:
        """
        Group tables into levels where all tables in the same level are
        independent of each other and can be generated concurrently.

        Level 0 = tables with no parents (roots).
        Level N = tables whose parents are all in levels < N.

        Returns:
            Ordered list of groups; tables within a group are parallelisable.
        """
        graph = dependency_graph.copy()
        levels: List[List[str]] = []
        while len(graph) > 0:
            ready = sorted(n for n in graph.nodes() if graph.in_degree(n) == 0)
            if not ready:
                cycle = nx.find_cycle(graph)
                cycle_nodes = " -> ".join(str(edge[0]) for edge in cycle)
                raise ValueError(
                    f"Circular dependencies detected in schemas: {cycle_nodes}"
                )
            levels.append(ready)
            graph.remove_nodes_from(ready)
        return levels

    @staticmethod
    def determine_generation_order(
        dependency_graph: nx.DiGraph
    ) -> List[str]:
        """
        Determine the optimal generation order based on a dependency graph.
        
        Args:
            dependency_graph: NetworkX DiGraph representing schema dependencies
            
        Returns:
            List of schema names in optimal generation order
        """
        try:
            return list(nx.topological_sort(dependency_graph))
        except nx.NetworkXUnfeasible as exc:
            raise ValueError(
                "Circular dependencies detected in schemas; generation order "
                "cannot be determined."
            ) from exc
        except Exception as e:
            raise ValueError(
                f"Could not determine schema generation order: {e}"
            ) from e
