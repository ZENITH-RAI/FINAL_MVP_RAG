"""
Actionable Operational Alerting Engine for Enterprise RAG Platform.

Defines:
- 10 Actionable Production Alert Rules
- Strict Severity Tiers (CRITICAL, WARNING, INFO)
- Explicit Ownership and Escalation Paths
- Operational Runbook Links
- Incident evaluation against live system health indicators
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import threading
from typing import Any, Dict, List, Optional


class AlertSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


class AlertStatus(str, Enum):
    FIRING = "FIRING"
    RESOLVED = "RESOLVED"


@dataclass
class AlertRule:
    """Specification of an operational alert condition."""
    alert_name: str
    severity: AlertSeverity
    owner: str
    escalation_path: str
    runbook_link: str
    description: str


# -----------------------------------------------------------------------------
# 10 ACTIONABLE PRODUCTION ALERT RULES
# -----------------------------------------------------------------------------
STANDARD_ALERT_RULES: Dict[str, AlertRule] = {
    "DATABASE_DEPENDENCY_DOWN": AlertRule(
        alert_name="DATABASE_DEPENDENCY_DOWN",
        severity=AlertSeverity.CRITICAL,
        owner="DataPlatform-Oncall",
        escalation_path="PagerDuty -> Data Oncall Lead -> VP Engineering",
        runbook_link="guides/CORPUS_LIFECYCLE_AND_RETENTION_GUIDE.md#database-recovery",
        description="PostgreSQL or pgvector storage engine is unreachable or failing health checks.",
    ),
    "MODEL_DEPENDENCY_FAILURE": AlertRule(
        alert_name="MODEL_DEPENDENCY_FAILURE",
        severity=AlertSeverity.CRITICAL,
        owner="ML-Platform-Oncall",
        escalation_path="PagerDuty -> ML Lead -> VP Engineering",
        runbook_link="guides/DEPLOYMENT_AND_OPERATIONS_MANUAL.md#model-fallback",
        description="External LLM or embedding provider reported recurring unrecoverable errors.",
    ),
    "QUEUE_SATURATION_CRITICAL": AlertRule(
        alert_name="QUEUE_SATURATION_CRITICAL",
        severity=AlertSeverity.CRITICAL,
        owner="RAG-Core-Oncall",
        escalation_path="PagerDuty -> Core Lead",
        runbook_link="guides/DEPLOYMENT_AND_OPERATIONS_MANUAL.md#queue-scaling",
        description="Request concurrency queue utilization exceeds 90% capacity.",
    ),
    "HIGH_ERROR_RATE": AlertRule(
        alert_name="HIGH_ERROR_RATE",
        severity=AlertSeverity.CRITICAL,
        owner="RAG-Core-Oncall",
        escalation_path="PagerDuty -> Core Lead",
        runbook_link="guides/DEPLOYMENT_AND_OPERATIONS_MANUAL.md#error-triage",
        description="Error rate across API endpoints exceeds 5% error budget.",
    ),
    "HIGH_TIMEOUT_RATE": AlertRule(
        alert_name="HIGH_TIMEOUT_RATE",
        severity=AlertSeverity.WARNING,
        owner="RAG-Core-Oncall",
        escalation_path="Slack Alert #rag-ops -> Core Lead",
        runbook_link="guides/DEPLOYMENT_AND_OPERATIONS_MANUAL.md#timeouts",
        description="Request timeout rate exceeds 2% threshold.",
    ),
    "RETRIEVAL_DEGRADATION": AlertRule(
        alert_name="RETRIEVAL_DEGRADATION",
        severity=AlertSeverity.WARNING,
        owner="Search-Team",
        escalation_path="Slack Alert #search-quality -> Search Lead",
        runbook_link="guides/RAG_EVALUATION_AND_REGRESSION_GUIDE.md#retrieval-tuning",
        description="Retrieval candidate yield or fallback relaxation rate degraded significantly.",
    ),
    "CITATION_VALIDATION_FAILURES": AlertRule(
        alert_name="CITATION_VALIDATION_FAILURES",
        severity=AlertSeverity.WARNING,
        owner="Quality-Team",
        escalation_path="Slack Alert #rag-quality -> QA Lead",
        runbook_link="guides/RAG_EVALUATION_AND_REGRESSION_GUIDE.md#grounding-diagnostics",
        description="Grounded citation validation failure rate exceeds acceptable quality gate.",
    ),
    "TENANT_ISOLATION_BREACH": AlertRule(
        alert_name="TENANT_ISOLATION_BREACH",
        severity=AlertSeverity.CRITICAL,
        owner="Security-Team",
        escalation_path="PagerDuty P0 -> SecOps Lead -> CISO",
        runbook_link="guides/SECURITY_AND_TENANT_ISOLATION.md#incident-response",
        description="Attempted cross-tenant data leak or unauthorized tenant boundary violation detected.",
    ),
    "BACKUP_FAILURE": AlertRule(
        alert_name="BACKUP_FAILURE",
        severity=AlertSeverity.WARNING,
        owner="DevOps-Oncall",
        escalation_path="Slack Alert #infra-alerts -> Infrastructure Lead",
        runbook_link="guides/STORAGE_AND_SECRETS_HARDENING.md#backup-restore",
        description="Scheduled automated snapshot or WAL backup routine failed.",
    ),
    "SECRET_CONFIG_ERROR": AlertRule(
        alert_name="SECRET_CONFIG_ERROR",
        severity=AlertSeverity.CRITICAL,
        owner="Security-Team",
        escalation_path="PagerDuty -> SecOps Lead",
        runbook_link="guides/STORAGE_AND_SECRETS_HARDENING.md#secret-rotation",
        description="Invalid, missing, or compromised secrets detected in startup configuration.",
    ),
}


@dataclass
class AlertInstance:
    """Live instantiated operational alert."""
    alert_name: str
    severity: str
    owner: str
    escalation_path: str
    runbook_link: str
    message: str
    status: str = AlertStatus.FIRING.value
    triggered_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    resolved_at: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AlertManager:
    """
    Manages evaluating alert conditions, maintaining active alerts, and recording alert history.
    """
    def __init__(self, rules: Optional[Dict[str, AlertRule]] = None):
        self.rules = rules or STANDARD_ALERT_RULES
        self._active_alerts: Dict[str, AlertInstance] = {}
        self._history: List[AlertInstance] = []
        self._lock = threading.Lock()

    def trigger(
        self,
        alert_name: str,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AlertInstance:
        """Fires an alert if rule exists."""
        rule = self.rules.get(alert_name)
        if not rule:
            rule = AlertRule(
                alert_name=alert_name,
                severity=AlertSeverity.WARNING,
                owner="Engineering-Oncall",
                escalation_path="Slack Alert",
                runbook_link="guides/DEPLOYMENT_AND_OPERATIONS_MANUAL.md",
                description="Custom alert rule",
            )

        msg = message or rule.description
        with self._lock:
            instance = AlertInstance(
                alert_name=rule.alert_name,
                severity=rule.severity.value,
                owner=rule.owner,
                escalation_path=rule.escalation_path,
                runbook_link=rule.runbook_link,
                message=msg,
                status=AlertStatus.FIRING.value,
                details=details or {},
            )
            self._active_alerts[alert_name] = instance
            self._history.append(instance)
            return instance

    def resolve(self, alert_name: str) -> Optional[AlertInstance]:
        """Marks an active alert as RESOLVED."""
        with self._lock:
            if alert_name in self._active_alerts:
                inst = self._active_alerts.pop(alert_name)
                inst.status = AlertStatus.RESOLVED.value
                inst.resolved_at = datetime.now(timezone.utc).isoformat()
                return inst
            return None

    def evaluate_system_health(
        self,
        database_healthy: bool,
        model_healthy: bool,
        queue_depth: int,
        max_queue: int,
        error_rate: float,
        timeout_rate: float,
        cross_tenant_breaches: int,
        citation_failure_rate: float = 0.0,
        retrieval_fallback_rate: float = 0.0,
        backup_failed: bool = False,
        config_error: bool = False,
    ) -> List[AlertInstance]:
        """
        Evaluates current operational telemetry against standard alert rules and fires alerts.
        """
        firing = []

        # 1. Database Failure
        if not database_healthy:
            firing.append(self.trigger("DATABASE_DEPENDENCY_DOWN", "PostgreSQL database or pgvector extension is unreachable."))
        else:
            self.resolve("DATABASE_DEPENDENCY_DOWN")

        # 2. Model Failure
        if not model_healthy:
            firing.append(self.trigger("MODEL_DEPENDENCY_FAILURE", "LLM or embedding model service reported unrecoverable failure."))
        else:
            self.resolve("MODEL_DEPENDENCY_FAILURE")

        # 3. Queue Saturation
        queue_ratio = (float(queue_depth) / float(max_queue)) if max_queue > 0 else 0.0
        if queue_ratio >= 0.90:
            firing.append(self.trigger("QUEUE_SATURATION_CRITICAL", f"Queue utilization at {queue_ratio * 100:.1f}% (depth={queue_depth}, max={max_queue})."))
        else:
            self.resolve("QUEUE_SATURATION_CRITICAL")

        # 4. Error Rate Spike
        if error_rate > 0.05:
            firing.append(self.trigger("HIGH_ERROR_RATE", f"Error rate {error_rate * 100:.2f}% exceeds 5% critical threshold."))
        else:
            self.resolve("HIGH_ERROR_RATE")

        # 5. Timeout Rate Spike
        if timeout_rate > 0.02:
            firing.append(self.trigger("HIGH_TIMEOUT_RATE", f"Timeout rate {timeout_rate * 100:.2f}% exceeds 2% threshold."))
        else:
            self.resolve("HIGH_TIMEOUT_RATE")

        # 6. Retrieval Degradation
        if retrieval_fallback_rate > 0.25:
            firing.append(self.trigger("RETRIEVAL_DEGRADATION", f"Retrieval fallback relaxation rate {retrieval_fallback_rate * 100:.1f}% indicates search degradation."))
        else:
            self.resolve("RETRIEVAL_DEGRADATION")

        # 7. Citation Failures
        if citation_failure_rate > 0.15:
            firing.append(self.trigger("CITATION_VALIDATION_FAILURES", f"Citation validation failure rate {citation_failure_rate * 100:.1f}% exceeds quality threshold."))
        else:
            self.resolve("CITATION_VALIDATION_FAILURES")

        # 8. Tenant Isolation Breach
        if cross_tenant_breaches > 0:
            firing.append(self.trigger("TENANT_ISOLATION_BREACH", f"Detected {cross_tenant_breaches} cross-tenant tampering or boundary violation attempts."))
        else:
            self.resolve("TENANT_ISOLATION_BREACH")

        # 9. Backup Failure
        if backup_failed:
            firing.append(self.trigger("BACKUP_FAILURE", "Automated database snapshot backup routine failed."))
        else:
            self.resolve("BACKUP_FAILURE")

        # 10. Secret / Config Error
        if config_error:
            firing.append(self.trigger("SECRET_CONFIG_ERROR", "Configuration or secrets validation failed."))
        else:
            self.resolve("SECRET_CONFIG_ERROR")

        return firing

    def get_active_alerts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [a.to_dict() for a in self._active_alerts.values()]

    def get_alert_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            return [a.to_dict() for a in self._history[-limit:]]

    def clear(self) -> None:
        with self._lock:
            self._active_alerts.clear()
            self._history.clear()


_GLOBAL_ALERT_MANAGER = AlertManager()


def get_alert_manager() -> AlertManager:
    """Returns the global AlertManager singleton."""
    return _GLOBAL_ALERT_MANAGER
