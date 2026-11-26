from gitlab import Gitlab
from gitlab.v4.objects import Project, ProjectPipeline

from typing import Dict
from logging import Logger

from ..config import GITLAB_CONFIG

class TriggerPipeline:
    def __init__(self, config: Dict = GITLAB_CONFIG, logger: Logger | None = None):
        self.logger = logger
        self.gitlab: Gitlab = self.get_gitlab(config)
        self.project: Project = self.__get_project(config["PROJECT"])
        self.trigger_token: str = config["TRIGGER"]
        
    def __get_project(self, project_id: str | int): 
        project: Project = self.gitlab.projects.get(project_id)
        
        if not (self.logger is None):
            self.logger.info(f"✅ Проект успешно загружен. ID: {project.id}")
        
        return project
    
    def start_trigger(self, data_url: str, ref: str = "main") -> ProjectPipeline:
        pipeline: ProjectPipeline = self.project.trigger_pipeline(
            ref=ref,
            token=self.trigger_token,
            variables={"DATA_URL": data_url}
        )
        
        if not (self.logger is None):
            self.logger.info(f"✅ Пайплайн успешно запущен. ID: {pipeline.id}, URL: {data_url}")
        
        return pipeline
        
    @staticmethod
    def get_gitlab(config: Dict) -> Gitlab:
        gl_url = config["URL"]
        gl_token = config["TOKEN"]
        
        gitlab = Gitlab(
            url=gl_url,
            private_token=gl_token
        )
        
        return gitlab