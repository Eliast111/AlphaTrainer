"""Coordenador de aprendizagem hibrida local/cloud com estado monitorizavel."""
from __future__ import annotations
import inspect
import threading
import time
import uuid
from copy import deepcopy

from hybrid.resources import ResourceMonitor
from hybrid.policy import ResourcePolicy, choose_target


class HybridJobError(RuntimeError):
    pass


class HybridLearningCoordinator:
    def __init__(self, *, local_runner=None, cloud_submitter=None,
                 cloud_getter=None, resource_monitor=None, policy=None,
                 history_limit=200):
        self.local_runner = local_runner
        self.cloud_submitter = cloud_submitter
        self.cloud_getter = cloud_getter
        self.resource_monitor = resource_monitor or ResourceMonitor()
        self.policy = policy or ResourcePolicy()
        self.history_limit = max(1, int(history_limit))
        self._lock = threading.RLock()
        self._jobs = {}
        self._threads = {}
        self._cancel = {}
        self._runner_arity = len(inspect.signature(local_runner).parameters) if local_runner else 0

    def resources(self):
        return self.resource_monitor.snapshot().to_dict()

    def set_policy(self, policy):
        if not isinstance(policy, ResourcePolicy):
            raise TypeError('policy deve ser ResourcePolicy.')
        with self._lock:
            self.policy = policy
        return policy.to_dict()

    def submit(self, owner_id, model_name, payload, mode='auto'):
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError('owner_id obrigatorio.')
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError('model_name obrigatorio.')
        if not isinstance(payload, dict):
            raise TypeError('payload deve ser um dicionario.')
        snapshot = self.resource_monitor.snapshot()
        target, reason = choose_target(mode, snapshot, self.policy,
                                       cloud_available=callable(self.cloud_submitter))
        job_id = uuid.uuid4().hex
        now = time.time()
        record = {
            'id': job_id, 'owner_id': owner_id, 'model_name': model_name,
            'target': target, 'mode': mode, 'reason': reason,
            'status': 'queued' if target == 'local' else 'submitted',
            'progress': 0.0, 'created_at': now, 'updated_at': now,
            'resource_snapshot': snapshot.to_dict(), 'result': None,
            'error': None, 'external_job_id': None,
        }
        with self._lock:
            self._jobs[job_id] = record
            self._trim()
        if target == 'cloud':
            try:
                external = self.cloud_submitter(owner_id, model_name, deepcopy(payload))
                with self._lock:
                    record['external_job_id'] = external.get('id') if isinstance(external, dict) else str(external)
                    record['status'] = external.get('status', 'queued') if isinstance(external, dict) else 'queued'
                    record['updated_at'] = time.time()
            except Exception as exc:
                with self._lock:
                    record['status'] = 'failed'
                    record['error'] = str(exc)[:240]
                    record['updated_at'] = time.time()
                raise HybridJobError('Nao foi possivel submeter o treino cloud.') from exc
        else:
            if not callable(self.local_runner):
                with self._lock:
                    record['status'] = 'failed'
                    record['error'] = 'Local runner indisponivel.'
                raise HybridJobError('Local runner indisponivel.')
            cancel_event = threading.Event()
            self._cancel[job_id] = cancel_event
            thread = threading.Thread(target=self._run_local,
                args=(job_id, deepcopy(payload), cancel_event),
                name='alpha-hybrid-' + job_id[:8], daemon=True)
            self._threads[job_id] = thread
            thread.start()
        return self.get(owner_id, job_id)

    def _run_local(self, job_id, payload, cancel_event):
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record['status'] = 'running'
            record['updated_at'] = time.time()
        def progress(current, total, metrics=None):
            total = max(1, int(total))
            with self._lock:
                item = self._jobs.get(job_id)
                if item:
                    item['progress'] = min(100.0, max(0.0, 100.0 * int(current) / total))
                    item['updated_at'] = time.time()
            return cancel_event.is_set()
        try:
            if self._runner_arity >= 4:
                result = self.local_runner(self._jobs[job_id], payload, progress, cancel_event)
            elif self._runner_arity >= 3:
                result = self.local_runner(self._jobs[job_id], payload, progress)
            else:
                result = self.local_runner(self._jobs[job_id], payload)
            with self._lock:
                item = self._jobs.get(job_id)
                if item:
                    item['result'] = result
                    item['status'] = 'cancelled' if cancel_event.is_set() else 'completed'
                    item['progress'] = 100.0 if item['status'] == 'completed' else item['progress']
                    item['updated_at'] = time.time()
        except Exception as exc:
            with self._lock:
                item = self._jobs.get(job_id)
                if item:
                    item['status'] = 'failed'
                    item['error'] = str(exc)[:240]
                    item['updated_at'] = time.time()
        finally:
            with self._lock:
                self._threads.pop(job_id, None)
                self._cancel.pop(job_id, None)

    def get(self, owner_id, job_id):
        with self._lock:
            item = self._jobs.get(job_id)
            if item is None or item['owner_id'] != owner_id:
                return None
            result = deepcopy(item)
        if result['target'] == 'cloud' and result.get('external_job_id') and callable(self.cloud_getter):
            external = self.cloud_getter(owner_id, result['external_job_id'])
            if external:
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current:
                        current['status'] = external.get('status', current['status'])
                        current['progress'] = external.get('progress', current['progress'])
                        current['result'] = external.get('result', current['result'])
                        current['error'] = external.get('error', current['error'])
                        current['updated_at'] = time.time()
                        result = deepcopy(current)
        return result

    def list(self, owner_id, limit=50):
        with self._lock:
            ids = [item['id'] for item in sorted(self._jobs.values(), key=lambda x: x['created_at'], reverse=True)
                   if item['owner_id'] == owner_id][:max(1, min(int(limit), 100))]
        return [self.get(owner_id, job_id) for job_id in ids]

    def cancel(self, owner_id, job_id):
        with self._lock:
            item = self._jobs.get(job_id)
            if item is None or item['owner_id'] != owner_id:
                return None
            if item['target'] != 'local' or item['status'] not in ('queued', 'running'):
                return False
            event = self._cancel.get(job_id)
            if event:
                event.set()
                item['status'] = 'cancelling'
                item['updated_at'] = time.time()
                return 'requested'
            return False

    def _trim(self):
        if len(self._jobs) <= self.history_limit:
            return
        removable = sorted((x for x in self._jobs.values()
                            if x['status'] in ('completed', 'failed', 'cancelled')),
                           key=lambda x: x['created_at'])
        while len(self._jobs) > self.history_limit and removable:
            self._jobs.pop(removable.pop(0)['id'], None)
