import pytest
from meterread.metrics import risk_coverage, summarize


def row(correct, confidence=.8, prediction=0):
    return {'exact':correct,'confidence':confidence,'prediction':prediction,
            'abs_error_reading_units':0 if correct else 7,'decision':'recapture',
            'digit_accuracy':1 if correct else .5,'latency_ms':2.,'baseline_exact':False}


def test_risk_curve_ties_do_not_depend_on_case_order():
    rows=[row(True),row(False)]
    assert risk_coverage(rows)==risk_coverage(rows[::-1])
    assert [p['risk'] for p in risk_coverage(rows)]==pytest.approx([.5,.5])
    assert summarize(rows)['aurc']==pytest.approx(.5)


def test_failed_ocr_is_failure_not_zero_error_or_accepted():
    rows=[row(True),row(False,confidence=0,prediction=None)]
    result=summarize(rows)
    assert result['exact_accuracy']==.5
    assert result['read_success_rate']==.5
    assert result['mae_reading_units_valid_reads']==0
    assert result['accepted_error_rate'] is None
