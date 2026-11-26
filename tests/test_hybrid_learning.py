import time
import unittest
from dataclasses import dataclass

from hybrid import (HybridLearningCoordinator, ResourcePolicy,
                    ResourcePolicyError, choose_target, local_is_safe)


@dataclass
class Snapshot:
    cpu_load_per_core: float = 0.1
    memory_percent: float = 30.0
    memory_available_mb: float = 512.0
    process_rss_mb: float = 20.0
    disk_free_mb: float = 1024.0
    cpu_count: int = 4
    def to_dict(self):
        return self.__dict__.copy()


class FakeMonitor:
    def __init__(self, snapshot=None):
        self.value = snapshot or Snapshot()
    def snapshot(self):
        return self.value


class HybridPolicyTests(unittest.TestCase):
    def test_local_preferred_when_resources_are_safe(self):
        target, reason = choose_target('auto', Snapshot(), ResourcePolicy(), True)
        self.assertEqual(target, 'local')
        self.assertEqual(reason, 'local_resources_available')

    def test_cloud_selected_when_memory_is_high(self):
        target, reason = choose_target('auto', Snapshot(memory_percent=96), ResourcePolicy(), True)
        self.assertEqual(target, 'cloud')
        self.assertEqual(reason, 'local_resources_limited')

    def test_cloud_selected_when_cpu_is_high(self):
        target, _ = choose_target('auto', Snapshot(cpu_load_per_core=1.5), ResourcePolicy(), True)
        self.assertEqual(target, 'cloud')

    def test_cloud_selected_when_disk_is_low(self):
        target, _ = choose_target('auto', Snapshot(disk_free_mb=10), ResourcePolicy(), True)
        self.assertEqual(target, 'cloud')

    def test_local_fallback_when_cloud_is_unavailable(self):
        target, reason = choose_target('auto', Snapshot(), ResourcePolicy(), False)
        self.assertEqual(target, 'local')
        self.assertEqual(reason, 'local_resources_available')

    def test_unsafe_local_without_cloud_is_rejected(self):
        with self.assertRaises(ResourcePolicyError):
            choose_target('auto', Snapshot(memory_percent=99), ResourcePolicy(), False)

    def test_forced_cloud_without_cloud_is_rejected(self):
        with self.assertRaises(ResourcePolicyError):
            choose_target('cloud', Snapshot(), ResourcePolicy(), False)

    def test_forced_local_still_obeys_safety_limits(self):
        with self.assertRaises(ResourcePolicyError):
            choose_target('local', Snapshot(memory_percent=99), ResourcePolicy(), True)

    def test_policy_validates_thresholds(self):
        with self.assertRaises(ValueError):
            ResourcePolicy(max_memory_percent=0)

    def test_local_is_safe_with_unknown_metrics(self):
        snap = Snapshot(cpu_load_per_core=None, memory_percent=None, disk_free_mb=None)
        self.assertTrue(local_is_safe(snap, ResourcePolicy()))


class HybridCoordinatorTests(unittest.TestCase):
    def wait(self, coordinator, owner, job_id):
        deadline = time.time() + 2
        while time.time() < deadline:
            item = coordinator.get(owner, job_id)
            if item['status'] in ('completed', 'failed', 'cancelled'):
                return item
            time.sleep(0.005)
        self.fail('Tarefa local nao terminou a tempo.')

    def test_local_job_runs_and_is_monitored(self):
        coordinator = HybridLearningCoordinator(
            local_runner=lambda job, payload: {'trained': payload['epochs']},
            resource_monitor=FakeMonitor())
        job = coordinator.submit('u1', 'm1', {'epochs': 3})
        done = self.wait(coordinator, 'u1', job['id'])
        self.assertEqual(done['status'], 'completed')
        self.assertEqual(done['result'], {'trained': 3})
        self.assertEqual(done['target'], 'local')

    def test_cloud_job_is_submitted_and_polled(self):
        cloud = lambda owner, model, payload: {'id': 'cloud-1', 'status': 'queued'}
        getter = lambda owner, job_id: {'status': 'completed', 'progress': 100, 'result': {'ok': True}}
        coordinator = HybridLearningCoordinator(cloud_submitter=cloud, cloud_getter=getter,
                                                resource_monitor=FakeMonitor())
        job = coordinator.submit('u1', 'm1', {'epochs': 1}, mode='cloud')
        self.assertEqual(job['target'], 'cloud')
        done = coordinator.get('u1', job['id'])
        self.assertEqual(done['status'], 'completed')
        self.assertEqual(done['result'], {'ok': True})

    def test_job_is_private_to_owner(self):
        coordinator = HybridLearningCoordinator(local_runner=lambda j, p: {'ok': True},
                                                resource_monitor=FakeMonitor())
        job = coordinator.submit('alice', 'm1', {})
        self.assertIsNone(coordinator.get('bob', job['id']))

    def test_list_only_returns_owner_jobs(self):
        coordinator = HybridLearningCoordinator(local_runner=lambda j, p: {'ok': True},
                                                resource_monitor=FakeMonitor())
        coordinator.submit('alice', 'm1', {})
        coordinator.submit('bob', 'm2', {})
        self.assertEqual(len(coordinator.list('alice')), 1)

    def test_cloud_submission_failure_is_reported(self):
        def fail(*args):
            raise RuntimeError('private internal detail')
        coordinator = HybridLearningCoordinator(cloud_submitter=fail,
                                                resource_monitor=FakeMonitor())
        with self.assertRaises(Exception):
            coordinator.submit('u', 'm', {}, mode='cloud')

    def test_resource_snapshot_is_exposed(self):
        coordinator = HybridLearningCoordinator(resource_monitor=FakeMonitor())
        result = coordinator.resources()
        self.assertEqual(result['memory_percent'], 30.0)
        self.assertIn('cpu_load_per_core', result)

    def test_cancel_requests_local_stop(self):
        import threading
        started = threading.Event()
        def runner(job, payload, progress, cancel):
            started.set()
            cancel.wait(1)
            return {'stopped': cancel.is_set()}
        coordinator = HybridLearningCoordinator(local_runner=runner,
                                                resource_monitor=FakeMonitor())
        job = coordinator.submit('u', 'm', {})
        self.assertTrue(started.wait(1))
        self.assertEqual(coordinator.cancel('u', job['id']), 'requested')
        done = self.wait(coordinator, 'u', job['id'])
        self.assertEqual(done['status'], 'cancelled')

    def test_cancel_other_users_job_is_hidden(self):
        coordinator = HybridLearningCoordinator(local_runner=lambda j, p: {},
                                                resource_monitor=FakeMonitor())
        job = coordinator.submit('alice', 'm', {})
        self.assertIsNone(coordinator.cancel('bob', job['id']))


if __name__ == '__main__':
    unittest.main()
