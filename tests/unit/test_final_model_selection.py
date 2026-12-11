import pandas as pd

from scripts.run_final_model_selection import metric, threshold_for_budget


def test_calibration_budget_uses_negative_ticker_days():
    rows=[]
    for i,score in enumerate([.9,.8,.7,.6,.5,.4,.3,.2,.1,.05]):
        rows.append({"ticker":f"T{i}","trading_date":"2025-01-02","label":0,
                     "probability":score,"prediction_time_et":"2025-01-02T10:00:00-05:00",
                     "first_hit_offset_minutes":None})
    d=pd.DataFrame(rows)
    threshold=threshold_for_budget(d,"probability",.2)
    result,_,_=metric(d,"probability",threshold)
    assert result["false_alarm_ticker_days"]==2
    assert result["false_alarm_rate"]==.2


def test_warning_after_positive_window_is_not_event_detection():
    d=pd.DataFrame([
        {"ticker":"AAA","trading_date":"2025-01-02","prediction_time_et":"2025-01-02T10:00:00-05:00",
         "label":1,"probability":.1,"first_hit_offset_minutes":5},
        {"ticker":"AAA","trading_date":"2025-01-02","prediction_time_et":"2025-01-02T10:06:00-05:00",
         "label":0,"probability":.9,"first_hit_offset_minutes":None},
        {"ticker":"BBB","trading_date":"2025-01-02","prediction_time_et":"2025-01-02T10:00:00-05:00",
         "label":0,"probability":.9,"first_hit_offset_minutes":None},
    ])
    result,detected,false_alarms=metric(d,"probability",.5)
    assert result["positive_ticker_days"]==1
    assert result["detected_events"]==0
    assert detected==[]
    assert false_alarms==[("BBB","2025-01-02")]
