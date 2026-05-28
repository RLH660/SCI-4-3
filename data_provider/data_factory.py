from data_provider.data_loader import (
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Custom,
    Dataset_M4,
    Dataset_CarbonSoft,
    Dataset_CarbonSoftMulti,
)
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'ECL': Dataset_Custom,
    'Traffic': Dataset_Custom,
    'Weather': Dataset_Custom,
    'm4': Dataset_M4,
    'CarbonSoft': Dataset_CarbonSoft,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    if args.data == 'CarbonSoft' and getattr(args, 'carbon_eval_mode', 'single') != 'single':
        Data = Dataset_CarbonSoftMulti
    timeenc = 0 if args.embed != 'timeF' else 1
    percent = args.percent

    if flag == 'test':
        shuffle_flag = False
        drop_last = False if args.data == 'CarbonSoft' else True
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'val':
        shuffle_flag = False if args.data == 'CarbonSoft' else True
        drop_last = False if args.data == 'CarbonSoft' else True
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    if args.data == 'm4':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
    elif args.data == 'CarbonSoft':
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns,
            date_col=args.carbon_date_col,
            hour_col=args.carbon_hour_col,
            op_time_col=args.carbon_op_time_col,
            load_col=args.carbon_load_col,
            target_col=args.carbon_target_col,
            split_train=args.carbon_split_train,
            split_val=args.carbon_split_val,
            include_state_prompt_features=bool(
                args.model == 'TimeLLM' and (
                    getattr(args, 'carbon_dynamic_prompt', 0)
                    or getattr(args, 'carbon_use_unit_meta', 0)
                )
            ),
            data_paths=getattr(args, 'carbon_multi_paths', ''),
            holdout_path=getattr(args, 'carbon_holdout_path', ''),
            eval_mode=getattr(args, 'carbon_eval_mode', 'single'),
            fewshot_ratio=getattr(args, 'carbon_fewshot_ratio', 0.05),
            include_unit_meta=bool(getattr(args, 'carbon_use_unit_meta', 0)),
        )
    else:
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns
        )
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
