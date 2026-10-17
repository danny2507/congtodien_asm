import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('analyze_history_abstention',Path(__file__).resolve().parents[1]/'scripts/analyze_history_abstention.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_history_abstention_falls_back_to_image_with_its_confidence():
    row={'effective_history_weight':'.001','prediction':'00123','confidence':'.99','truth':'secret','scenario':'secret'}
    image={'prediction':'00999','confidence':'.7'}
    decision=module.decision(row,image)
    assert decision['history_abstained'] and decision['prediction']=='00999'
    assert decision['confidence']==.7 and decision['reading_status']=='review_or_recapture'
    row['truth']='different';row['scenario']='clean'
    assert module.decision(row,image)==decision
    row['effective_history_weight']='.01'
    assert not module.decision(row,image)['history_abstained']
    assert module.decision(row,image)['prediction']=='00123'


def test_history_rejection_does_not_imply_reading_abstention():
    d=module.decision({'effective_history_weight':'0','prediction':'00123','confidence':'.3'},
                      {'prediction':'00999','confidence':'.98'})
    assert d['history_abstained'] and d['reading_status']=='candidate'


def test_ranking_metrics_handle_ties_and_direction_without_threshold_tuning():
    assert module.auc([1,0,1,0],[.9,.1,.8,.2])==1
    assert module.auc([1,0],[.5,.5])==.5
    assert module.ap([1,0],[.5,.5])==.5
    assert module.ap([1,0,1,0],[.9,.1,.8,.2])==1
    assert module.auc([1,1],[.2,.5]) is None
