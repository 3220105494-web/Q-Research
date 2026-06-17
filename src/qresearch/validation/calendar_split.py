"""Walk-forward calendar split using trading sessions."""
from qresearch.portfolio.calendar import TradingCalendar
from qresearch.validation.models import FoldRange, WalkForwardConfig


def generate_folds(dates: list, config: WalkForwardConfig) -> list[FoldRange]:
    """Generate Train/Validation/Test fold ranges from trading calendar."""
    cal = TradingCalendar(dates)
    n = len(cal)
    folds = []
    fold_id = 0
    t = config.train_sessions
    v = config.validation_sessions
    test = config.test_sessions
    step = config.step_sessions

    while True:
        train_end_idx = t + fold_id * step - 1
        val_start_idx = train_end_idx + 1 + config.embargo_sessions
        val_end_idx = val_start_idx + v - 1
        test_start_idx = val_end_idx + 1
        test_end_idx = test_start_idx + test - 1

        if test_end_idx >= n:
            break

        folds.append(FoldRange(
            fold_id=fold_id,
            train_start=cal._dates[0].date() if config.mode == "expanding" else cal._dates[max(0, train_end_idx - t + 1)].date(),
            train_end=cal._dates[train_end_idx].date(),
            validation_start=cal._dates[val_start_idx].date(),
            validation_end=cal._dates[val_end_idx].date(),
            test_start=cal._dates[test_start_idx].date(),
            test_end=cal._dates[test_end_idx].date(),
            train_sessions=t, validation_sessions=v, test_sessions=test,
        ))
        fold_id += 1

    return folds
