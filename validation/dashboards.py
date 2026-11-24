from evidently.sdk.models import DashboardPanelPlot, PanelMetric
from evidently.ui.workspace import Project, ProjectID
from evidently.legacy.ui.dashboards import (
    DashboardPanelTestSuite,
    DashboardPanelTestSuiteCounter,
    ReportFilter,
    TestSuitePanelType,
    CounterAgg,
)

from evidently.legacy.tests.base_test import TestStatus
from evidently.legacy.renderers.html_widgets import WidgetSize

from typing import Union, Dict, List

def _get_panels() -> List[Dict[str, DashboardPanelPlot]]:
    QualityPanel: Dict[str, DashboardPanelPlot] = {}
        
    QualityPanel["MissingValues"] = DashboardPanelPlot(
        title = "MissingValues",
        subtitle="Data quality panel",
        size = "full",
        values = [
            PanelMetric(
                legend = "share of missing values",
                metric = "DatasetMissingValuesMetric",
                metric_labels = {"value_type": "share"},
                tags = ["quality"]
            ),
            
        ],
    plot_params={"plot_type": "line"}
    )
    
    QualityPanel["ZeroValues"] = DashboardPanelPlot(
            title = "ZeroValues",
            subtitle="Data quality panel",
            size = "full",
            values = [
                PanelMetric(
                    legend = "share of 'zero' values",
                    metric = "ZeroVarianceColumnsShare",
                    metric_labels = {"value_type": "share"},
                    tags = ["quality"]
                ),
                
            ],
        plot_params={"plot_type": "line"}
        )
    
    
    DriftPanel: Dict[str, DashboardPanelPlot] = {}
    
    DriftPanel["DriftColumns"] = DashboardPanelPlot(
            title = "DriftColumns",
            subtitle="Data drift panel",
            size = "full",
            values = [
                PanelMetric(
                    legend = "share of drifted columns",
                    metric = "DriftedColumnsCount",
                    metric_labels = {"value_type": "share"},
                    tags = ["drift"]
                ),
                
            ],
        plot_params={"plot_type": "line"}
        )


    # TestPanel: Dict[str, Union[DashboardPanelTestSuite, DashboardPanelTestSuiteCounter]] = {}
    
    # TestPanel["QualityTests"] = DashboardPanelTestSuite(
    #     title="Тесты по Quality",
    #     filter=ReportFilter(
    #         metadata_values = {},
    #         tag_values=["quality"], 
    #         include_test_suites=True
    #     ),
    #     panel_type=TestSuitePanelType.DETAILED,
    #     size=WidgetSize.FULL,
    # )
    
    # TestPanel["DriftTests"] = DashboardPanelTestSuite(
    #     title="Тесты по Drift",
    #     filter=ReportFilter(
    #         metadata_values = {},
    #         tag_values=["drift"], 
    #         include_test_suites=True
    #     ),
    #     panel_type=TestSuitePanelType.DETAILED,
    #     size=WidgetSize.FULL,
    # )
    
    # TestPanel["AggTests"] = DashboardPanelTestSuiteCounter(
    #     title="Проваленные тесты (Последний запуск)",
    #     filter=ReportFilter(
    #         metadata_values = {},
    #         tag_values=["quality", "drift"], 
    #         include_test_suites=True
    #     ),
    #     statuses=[TestStatus.FAIL],
    #     agg=CounterAgg.LAST,
    #     size=WidgetSize.HALF
    # )
        
        
    return [QualityPanel, DriftPanel]

def run_dash(
    project: Project,
    tab_name: str
):
    if not isinstance(project, Project):
        raise TypeError(
            f""" 
            'project' must have type 'Project'!
            But a '{type(project)}' type was passed.
            """
        )
        
    for panel_group in _get_panels():
        for subpanel in panel_group.values():
            # Сначала удаляем старую панель с таким же заголовком, если она есть
            try:
                project.dashboard.delete_panel(
                    panel=subpanel.title, 
                    tab=tab_name
                )
            except Exception:
                # Панели с таким названием нет — это нормально
                pass
            
            # Теперь добавляем свежую панель
            project.dashboard.add_panel(
                panel=subpanel,
                tab=tab_name
            )
            
    project.save()
    
    

