import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true, eps=1e-8):
    denom = np.where(np.abs(true) < eps, eps, np.abs(true))
    return np.mean(np.abs((pred - true) / denom))


def MSPE(pred, true, eps=1e-8):
    denom = np.where(np.abs(true) < eps, eps, np.abs(true))
    return np.mean(np.square((pred - true) / denom))


def R2(pred, true, eps=1e-8):
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    return 1 - ss_res / (ss_tot + eps)


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


def metric_with_r2(pred, true):
    mae, mse, rmse, mape, mspe = metric(pred, true)
    r2 = R2(pred, true)
    return mae, mse, rmse, mape, mspe, r2
