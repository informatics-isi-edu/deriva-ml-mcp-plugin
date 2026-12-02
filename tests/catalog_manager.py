"""Session-scoped test catalog management for the integration suite.

Adapted from deriva-ml's ``tests/catalog_manager.py`` (deriva-ml commit
``94446c03``), which is not shipped with the deriva-ml package and so
cannot be imported. The strategy is the same as deriva-ml's:

1. Create ONE ML catalog per test session (expensive, ~5-10 s).
2. Reset its data between tests (cheap): clear ML + domain tables, drop
   dynamically created tables, clear history, re-seed the
   unknown-provenance sentinels.
3. Populate lazily and monotonically -- EMPTY -> POPULATED ->
   WITH_FEATURES -> WITH_DATASETS -- so each test pays only for the
   state it needs. Each level is built by its own execution, exactly as
   in deriva-ml, so provenance tests see realistic multi-execution
   history.

Differences from the deriva-ml original: the unused module-level helper
functions are dropped. When deriva-ml changes its reset table lists or
population steps, mirror the change here.

Example:
    >>> manager = CatalogManager("localhost")  # doctest: +SKIP
    >>> manager.reset()  # doctest: +SKIP
    >>> ml, description = manager.ensure_datasets(tmp_path)  # doctest: +SKIP
    >>> manager.destroy()  # doctest: +SKIP
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from urllib.parse import quote as urlquote

from deriva.core import ErmrestCatalog
from deriva.core.datapath import DataPathException
from deriva_ml import DerivaML
from deriva_ml.core.definitions import MLVocab
from deriva_ml.demo_catalog import (
    DatasetDescription,
    create_demo_datasets,
    create_demo_features,
    create_domain_schema,
    populate_demo_catalog,
)
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.schema import create_ml_catalog


class CatalogState(Enum):
    """Population level of the test catalog (monotonic until reset).

    Example:
        >>> CatalogState.EMPTY.value < CatalogState.WITH_DATASETS.value
        True
    """

    EMPTY = auto()  # Schema only (plus the provenance sentinels)
    POPULATED = auto()  # Subjects / images loaded
    WITH_FEATURES = auto()  # Demo features defined and valued
    WITH_DATASETS = auto()  # Demo dataset hierarchy created


@dataclass
class CatalogManager:
    """Own one test catalog for a whole pytest session.

    Attributes:
        hostname: Deriva server hostname.
        domain_schema: Name of the demo domain schema.
        project_name: Project name used for the ML catalog.
        catalog: The underlying ``ErmrestCatalog``.
        catalog_id: The catalog identifier.
        state: Current population level.

    Example:
        >>> manager = CatalogManager("localhost")  # doctest: +SKIP
        >>> manager.catalog_id  # doctest: +SKIP
        '1234'
    """

    hostname: str
    domain_schema: str = "test-schema"
    project_name: str = "ml-mcp-test"
    catalog: ErmrestCatalog | None = field(default=None, init=False)
    catalog_id: str | int | None = field(default=None, init=False)
    state: CatalogState = field(default=CatalogState.EMPTY, init=False)
    _dataset_description: DatasetDescription | None = field(default=None, init=False)
    _logger: logging.Logger = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Create the catalog as soon as the manager is constructed."""
        self._logger = logging.getLogger(__name__)
        self._create_catalog()

    def _create_catalog(self) -> None:
        """Create the ML catalog and the demo domain schema."""
        self._logger.info(f"Creating test catalog on {self.hostname}")
        self.catalog = create_ml_catalog(self.hostname, project_name=self.project_name)
        self.catalog_id = self.catalog.catalog_id
        create_domain_schema(self.catalog, self.domain_schema)
        self.state = CatalogState.EMPTY
        self._logger.info(f"Created catalog {self.catalog_id}")

    def destroy(self) -> None:
        """Delete the catalog.

        Example:
            >>> manager.destroy()  # doctest: +SKIP
        """
        if self.catalog:
            self._logger.info(f"Deleting catalog {self.catalog_id}")
            self.catalog.delete_ermrest_catalog(really=True)
            self.catalog = None
            self.catalog_id = None
            self.state = CatalogState.EMPTY

    def reset(self, force: bool = False) -> None:
        """Reset the catalog to EMPTY (schema + sentinels, no data).

        Args:
            force: Reset even if the state is already EMPTY.

        Example:
            >>> manager.reset()  # doctest: +SKIP
        """
        if self.state == CatalogState.EMPTY and not force:
            self._logger.debug("Catalog already empty, skipping reset")
            return

        self._logger.debug("Resetting catalog to empty state")
        pb = self.catalog.getPathBuilder()
        ml_path = pb.schemas["deriva-ml"]
        domain_path = pb.schemas[self.domain_schema]

        # ML schema tables, in dependency order.
        for t in [
            "Dataset_Execution",
            "Directory_Dataset",  # Before Dataset: non-cascading FK blocks Dataset deletion.
            "Dataset_Version",
            "Dataset_Dataset",
            "Dataset",
            "Workflow_Execution",
            "Execution",
            "Workflow",
        ]:
            self._delete_table_data(ml_path, t)

        # Domain association tables, feature tables, report tables, then
        # data tables (FK children before parents), then domain vocabularies.
        for t in [
            "Image_Dataset_Legacy",
            "Dataset_Subject",
            "Dataset_Image",
            "Image_Subject",
            "ClinicalRecord_Observation",
            "Execution_Image_BoundingBox",
            "Execution_Image_Quality",
            "Execution_Subject_Health",
            "OCR_Report",
            "Report",
            "ClinicalRecord",
            "Image",
            "Observation",
            "Subject",
            "SubjectHealth",
            "ImageQuality",
        ]:
            self._delete_table_data(domain_path, t)

        # ML vocabularies (Dataset_Type, Workflow_Type, Asset_Type) are kept:
        # they hold system-required terms seeded at schema initialization.

        # Drop every domain table not created by create_domain_schema() or the
        # initial asset/element registration.
        self._drop_dynamic_tables(
            {
                "Subject",
                "Image",
                "Observation",
                "ClinicalRecord",
                "ClinicalRecord_Observation",
                "Image_Dataset_Legacy",
                "Report",
                "OCR_Report",
                "Image_Asset_Type",
                "Image_Execution",
                "Dataset_Subject",
                "Dataset_Image",
            }
        )

        self._clear_history()

        # The deletes above wipe the unknown-provenance sentinel Workflow and
        # Execution that initialize_ml_schema seeds; an "empty" catalog must
        # still carry them. _ensure_sentinels is idempotent.
        from deriva_ml.schema.create_schema import _ensure_sentinels

        _ensure_sentinels(ml_path)

        self.state = CatalogState.EMPTY
        self._dataset_description = None

    def _delete_table_data(self, schema_path, table_name: str) -> None:
        """Delete all rows from a table, ignoring tables that don't exist."""
        try:
            schema_path.tables[table_name].path.delete()
        except (DataPathException, KeyError):
            pass
        except Exception as e:  # noqa: BLE001 -- table may not exist in every configuration
            self._logger.debug(f"Could not delete from {table_name}: {e}")

    def _drop_dynamic_tables(self, permanent_tables: set[str]) -> None:
        """Drop domain tables not in ``permanent_tables``, leaves first.

        Repeatedly attempts to drop the remaining tables, deferring any that
        still have inbound FK dependencies; each pass drops at least one leaf.
        """
        try:
            model = self.catalog.getCatalogModel()
            if self.domain_schema not in model.schemas:
                return
            dynamic_tables = {
                t for t in model.schemas[self.domain_schema].tables if t not in permanent_tables
            }
            for _ in range(len(dynamic_tables) + 1):
                if not dynamic_tables:
                    break
                model = self.catalog.getCatalogModel()
                schema = model.schemas[self.domain_schema]
                deferred: set[str] = set()
                dropped_any = False
                for t in sorted(dynamic_tables):
                    if t not in schema.tables:
                        continue
                    try:
                        schema.tables[t].drop()
                        dropped_any = True
                    except Exception as e:  # noqa: BLE001
                        err = str(e).lower()
                        if "depend" in err or "foreign key" in err or "conflict" in err:
                            deferred.add(t)
                        else:
                            self._logger.warning(f"Could not drop {t}: {e}")
                dynamic_tables = deferred
                if not dropped_any and dynamic_tables:
                    break
            if dynamic_tables:
                self._logger.warning(f"Could not drop tables: {sorted(dynamic_tables)}")
        except Exception as e:  # noqa: BLE001
            self._logger.warning(f"Error in _drop_dynamic_tables: {e}")

    def _clear_history(self) -> None:
        """Delete catalog history snapshots up to now."""
        try:
            latest = self.catalog.get("/").json()["snaptime"]
            self.catalog.delete(f"/history/,{urlquote(latest)}")
        except Exception as e:  # noqa: BLE001
            self._logger.debug(f"Could not clear history: {e}")

    def get_ml_instance(self, working_dir: Path | str) -> DerivaML:
        """Return a ``DerivaML`` bound to this catalog.

        Args:
            working_dir: Working directory for the instance.

        Returns:
            A connected ``DerivaML``.

        Example:
            >>> ml = manager.get_ml_instance(tmp_path)  # doctest: +SKIP
        """
        return DerivaML(
            self.hostname,
            self.catalog_id,
            default_schema=self.domain_schema,
            working_dir=working_dir,
            use_minid=False,
        )

    def ensure_populated(self, working_dir: Path | str) -> DerivaML:
        """Ensure subjects and images are loaded (one "Test Population" execution).

        Args:
            working_dir: Working directory for the instance.

        Returns:
            A ``DerivaML`` over the populated catalog.

        Example:
            >>> ml = manager.ensure_populated(tmp_path)  # doctest: +SKIP
        """
        ml = self.get_ml_instance(working_dir)
        if self.state.value >= CatalogState.POPULATED.value:
            # The state flag can be stale if a test emptied tables without
            # resetting the manager; verify before trusting it.
            try:
                subjects = list(
                    self.catalog.getPathBuilder()
                    .schemas[self.domain_schema]
                    .tables["Subject"]
                    .path.entities()
                    .fetch()
                )
                if subjects:
                    return ml
            except Exception:  # noqa: BLE001
                pass
            self.state = CatalogState.EMPTY

        self._add_workflow_type(ml)
        workflow = ml.create_workflow(name="Test Population", workflow_type="Test Workflow")
        execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
        with execution.execute() as exe:
            populate_demo_catalog(exe)
        self.state = CatalogState.POPULATED
        return ml

    def ensure_features(self, working_dir: Path | str) -> DerivaML:
        """Ensure the demo features exist and are valued (one "Feature Creation" execution).

        Args:
            working_dir: Working directory for the instance.

        Returns:
            A ``DerivaML`` over the catalog with features.

        Example:
            >>> ml = manager.ensure_features(tmp_path)  # doctest: +SKIP
        """
        ml = self.ensure_populated(working_dir)
        if self.state.value >= CatalogState.WITH_FEATURES.value:
            try:
                names = list(
                    self.catalog.getPathBuilder()
                    .schemas["deriva-ml"]
                    .tables["Feature_Name"]
                    .path.entities()
                    .fetch()
                )
                if names:
                    return ml
            except Exception:  # noqa: BLE001
                pass
            self.state = CatalogState.POPULATED

        workflow = ml.create_workflow(name="Feature Creation", workflow_type="Test Workflow")
        execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
        with execution.execute() as exe:
            create_demo_features(exe)
        execution.commit_output_assets()
        self.state = CatalogState.WITH_FEATURES
        return ml

    def ensure_datasets(self, working_dir: Path | str) -> tuple[DerivaML, DatasetDescription]:
        """Ensure the demo dataset hierarchy exists (one "Dataset Creation" execution).

        Args:
            working_dir: Working directory for the instance.

        Returns:
            ``(DerivaML, DatasetDescription)`` -- the description is the
            created hierarchy, with each node's ``dataset`` set.

        Example:
            >>> ml, description = manager.ensure_datasets(tmp_path)  # doctest: +SKIP
        """
        ml = self.ensure_features(working_dir)
        if self.state == CatalogState.WITH_DATASETS and self._dataset_description:
            try:
                datasets = list(
                    self.catalog.getPathBuilder()
                    .schemas["deriva-ml"]
                    .tables["Dataset"]
                    .path.entities()
                    .fetch()
                )
                if datasets:
                    return ml, self._dataset_description
            except Exception:  # noqa: BLE001
                pass
            self.state = CatalogState.WITH_FEATURES
            self._dataset_description = None

        workflow = ml.create_workflow(name="Dataset Creation", workflow_type="Test Workflow")
        execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
        with execution.execute() as exe:
            self._dataset_description = create_demo_datasets(exe)
        execution.commit_output_assets()
        self.state = CatalogState.WITH_DATASETS
        return ml, self._dataset_description

    def _add_workflow_type(self, ml: DerivaML) -> None:
        """Add the "Test Workflow" Workflow_Type term if it is missing."""
        try:
            ml.lookup_term(MLVocab.workflow_type, "Test Workflow")
        except Exception:  # noqa: BLE001
            ml.add_term(
                MLVocab.workflow_type, "Test Workflow", description="Workflow type for testing"
            )
