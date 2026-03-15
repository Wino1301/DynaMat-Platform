"""
SHPB Test Writer - Test Ingestion Workflow

Workflow orchestrator that delegates all RDF generation to InstanceWriter.
Uses StateToInstancesConverter to convert form-data-driven analysis state
into RDF instances for TTL serialization.

Architecture:
- SHPBTestWriter: Orchestrator for the ingestion workflow
- StateToInstancesConverter: Converts form-data state to RDF instances
- InstanceWriter: Generic RDF engine (handles all TTL generation)
"""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any, TYPE_CHECKING
import pandas as pd
import numpy as np

from dynamat.config import config

from .csv_data_handler import CSVDataHandler
from .state_instances import StateToInstancesConverter

# Type hints only - avoid circular import at runtime
if TYPE_CHECKING:
    from dynamat.gui.parsers.instance_writer import InstanceWriter
    from dynamat.gui.core.form_validator import ValidationResult

logger = logging.getLogger(__name__)


class SHPBTestWriter:
    """
    Workflow orchestrator for SHPB test data ingestion.

    All RDF generation is delegated to InstanceWriter using batch creation methods.
    StateToInstancesConverter reads form-data dicts from the analysis state.

    Workflow:
    1. Validate DataFrame
    2. Save CSV file(s) (raw, and processed if provided)
    3. Build all RDF instances from analysis state
    4. Save all instances to single TTL file
    5. Update specimen with test link

    Example:
        >>> ontology_manager = OntologyManager()
        >>> writer = SHPBTestWriter(ontology_manager)
        >>> test_path, validation = writer.ingest_from_state(state, raw_df, results)
    """

    def __init__(self, ontology_manager, qudt_manager=None):
        """
        Initialize SHPB test writer.

        Args:
            ontology_manager: OntologyManager instance
            qudt_manager: QUDTManager for unit conversions
        """
        # Lazy import to avoid circular dependency
        from dynamat.gui.parsers.instance_writer import InstanceWriter

        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.instance_writer = InstanceWriter(ontology_manager, qudt_manager)

        logger.info("SHPBTestWriter initialized")

    def ingest_from_state(
        self,
        state,
        raw_data_df: pd.DataFrame,
        processed_results: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[Optional[Path], "ValidationResult"]:
        """Ingest SHPB test from form-data-driven analysis state.

        Reads directly from the state's form-data dicts and converts to
        RDF instances via StateToInstancesConverter.

        Args:
            state: SHPBAnalysisState with form-data dicts populated
            raw_data_df: DataFrame with columns 'time', 'incident', 'transmitted'
            processed_results: Optional dict from StressStrainCalculator.calculate()

        Returns:
            Tuple of (test_file_path, validation_result)
        """
        logger.info(f"Starting SHPB test ingestion for: {state.test_id}")

        try:
            # Step 1: Validate
            csv_handler = CSVDataHandler(raw_data_df)
            csv_handler.validate_structure()

            # Step 2: Save CSV files
            specimen_dir = self._get_specimen_directory(state.specimen_uri or '')
            self._create_directory_structure(specimen_dir)

            test_id_clean = state.test_id.replace('-', '_')
            raw_filename = f"{test_id_clean}_raw.csv"
            csv_path = specimen_dir / 'raw' / raw_filename
            csv_handler.save_to_csv(csv_path)

            processed_csv_path = None
            if processed_results is not None:
                processed_csv_path = self._save_processed_csv(
                    processed_results, specimen_dir, state.test_id
                )

            # Step 3: Build all instances from state
            converter = StateToInstancesConverter()
            all_instances = converter.build_all_instances(
                state, raw_data_df, processed_results
            )

            # Step 4: Save to TTL
            test_file_path, validation_result = self._save_test_file(
                all_instances, specimen_dir, state.test_id
            )

            if not test_file_path:
                logger.warning("Test ingestion failed validation")
                return None, validation_result

            # Step 5: Link test to specimen
            test_uri = f"dyn:{test_id_clean}"
            self._link_test_to_specimen(
                state.specimen_uri or '', test_uri, specimen_dir
            )

            logger.info(f"Test ingestion completed: {test_file_path}")
            return test_file_path, validation_result

        except Exception as e:
            logger.error(f"Test ingestion failed: {e}", exc_info=True)
            raise

    def _get_specimen_directory(self, specimen_uri: str) -> Path:
        """
        Resolve specimen URI to directory path.

        Args:
            specimen_uri: Specimen URI (e.g., "dyn:DYNML_A356_00001")

        Returns:
            Path to specimen directory

        Raises:
            FileNotFoundError: If specimen directory doesn't exist
        """
        # Extract specimen ID from URI
        if specimen_uri.startswith('dyn:'):
            specimen_id = specimen_uri.replace('dyn:', '')
        elif '#' in specimen_uri:
            specimen_id = specimen_uri.split('#')[-1]
        else:
            specimen_id = specimen_uri

        # Convert underscores to hyphens for directory name
        specimen_dir_name = specimen_id.replace('_', '-')

        # Construct path
        specimen_dir = config.SPECIMENS_DIR / specimen_dir_name

        # Check if directory exists
        if not specimen_dir.exists():
            raise FileNotFoundError(
                f"Specimen directory not found: {specimen_dir}. "
                f"Please ensure specimen '{specimen_id}' exists."
            )

        logger.debug(f"Resolved specimen URI '{specimen_uri}' to directory: {specimen_dir}")
        return specimen_dir

    def _create_directory_structure(self, specimen_dir: Path) -> Dict[str, Path]:
        """
        Create raw/ and processed/ subdirectories.

        Args:
            specimen_dir: Specimen directory path

        Returns:
            Dict with 'raw' and 'processed' paths
        """
        raw_dir = specimen_dir / 'raw'
        processed_dir = specimen_dir / 'processed'

        raw_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        logger.debug(f"Created directories: raw/, processed/ in {specimen_dir}")

        return {
            'raw': raw_dir,
            'processed': processed_dir
        }

    def _save_processed_csv(
        self,
        results: Dict[str, np.ndarray],
        specimen_dir: Path,
        test_id: str
    ) -> Path:
        """
        Save processed results dictionary to CSV in processed/ subdirectory.

        Args:
            results: Dictionary from StressStrainCalculator.calculate()
            specimen_dir: Specimen directory
            test_id: Test ID

        Returns:
            Path to saved CSV file
        """
        processed_df = pd.DataFrame(results)

        filename = f"{test_id.replace('-', '_')}_processed.csv"
        csv_path = specimen_dir / 'processed' / filename

        processed_df.to_csv(csv_path, index=False, float_format='%.6e')

        logger.debug(f"Saved processed CSV: {csv_path} ({len(processed_df)} rows, {len(results)} columns)")
        return csv_path

    def _link_test_to_specimen(
        self,
        specimen_uri: str,
        test_uri: str,
        specimen_dir: Path
    ):
        """
        Link test to specimen by updating specimen TTL.

        Args:
            specimen_uri: Specimen URI
            test_uri: Test URI
            specimen_dir: Specimen directory
        """
        # Extract specimen ID from URI (consistent with _get_specimen_directory)
        if specimen_uri.startswith('dyn:'):
            specimen_id = specimen_uri.replace('dyn:', '')
        elif '#' in specimen_uri:
            specimen_id = specimen_uri.split('#')[-1]
        else:
            specimen_id = specimen_uri

        # Convert underscores to hyphens for filename
        specimen_id = specimen_id.replace('_', '-')

        # Find specimen TTL file
        specimen_ttl = specimen_dir / f"{specimen_id}_specimen.ttl"

        if not specimen_ttl.exists():
            logger.warning(f"Specimen TTL not found: {specimen_ttl}. Test link will not be created.")
            return

        # Update specimen with test link
        updates = {
            'dyn:hasSHPBCompressionTest': test_uri
        }

        try:
            self.instance_writer.update_instance(
                instance_uri=specimen_uri,
                updates=updates,
                ttl_file=specimen_ttl
            )
            logger.info(f"Linked test {test_uri} to specimen {specimen_uri}")

        except Exception as e:
            logger.error(f"Failed to link test to specimen: {e}")
            # Don't raise - test can still be saved even if link fails

    def _save_test_file(
        self,
        all_instances: List[tuple],
        specimen_dir: Path,
        test_id: str
    ) -> Tuple[Optional[Path], "ValidationResult"]:
        """
        Save test TTL file with all instances using batch write.

        Uses InstanceWriter.write_multi_instance_file() for atomic batch operation
        with single validation pass.

        Args:
            all_instances: List of (form_data, class_uri, instance_id) tuples
            specimen_dir: Specimen directory
            test_id: Test ID

        Returns:
            Tuple of (file_path, validation_result)
        """
        test_filename = f"{test_id.replace('-', '_')}.ttl"
        test_file_path = specimen_dir / test_filename

        # Use batch write method
        file_path, validation_result = self.instance_writer.write_multi_instance_file(
            instances=all_instances,
            output_path=test_file_path,
            skip_validation=True
        )

        if file_path:
            logger.info(f"Test file saved with {len(all_instances)} instances: {test_file_path}")
        else:
            logger.error(f"Batch validation failed: {validation_result.get_summary()}")

        return Path(file_path) if file_path else None, validation_result
