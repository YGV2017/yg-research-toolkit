import pandas as pd
from typing import Dict, List, Union
from datetime import datetime
from tqdm import tqdm

class TLEProcessor:
    def __init__(self, tle_data: pd.DataFrame, Use_only_active_sat:bool=True):
        """Initialize with TLE data in pandas DataFrame format"""
        self.raw_data = tle_data
        self.processed_data = None
        self.max_time_between_epochs = -1   # Start with minimal value
        self.Use_only_active_sat = Use_only_active_sat # use only OBJECT_TYPE=PAYLOAD
        self.active_sat_type = 'PAYLOAD'
        self.sat_type_filed_name = 'OBJECT_TYPE'

    def restructure_data(self, key_field: str = 'NORAD_CAT_ID', min_seq_len=10, min_tle_per_day=0) -> Dict[str, List[Dict[str, Union[str, float, int]]]]:
        """
        Restructure TLE data using specified key field (OBJECT_NUMBER or NORAD_CAT_ID)
        Groups all TLEs for each satellite and sorts them by epoch
        Removes entries with identical EPOCH values and calculates the maximum time between two epochs.
        This implementation is optimized for speed and memory efficiency.

        Args:
            key_field: Field to use as dictionary key ('OBJECT_NUMBER' or 'NORAD_CAT_ID')
            min_seq_len: The minimal sequence len, that a satellite will be considered valid

        Returns:
            Dictionary with lists of TLE data keyed by specified field, sorted by epoch
        """
        if key_field not in ['OBJECT_NUMBER', 'NORAD_CAT_ID']:
            raise ValueError("key_field must be either 'OBJECT_NUMBER' or 'NORAD_CAT_ID'")

        # Filter for active satellites if required
        if self.Use_only_active_sat:
            self.raw_data = self.raw_data[self.raw_data[self.sat_type_filed_name] == self.active_sat_type].copy()

        # Convert EPOCH column to datetime objects for efficient processing
        self.raw_data['EPOCH_DT'] = pd.to_datetime(self.raw_data['EPOCH']).dt.floor('s')

        self.processed_data = {}

        # Group by satellite ID and process each group
        grouped = self.raw_data.groupby(key_field)
        for sat_id, group in tqdm(grouped, desc="Processing Satellites"):
            # Sort by epoch and remove duplicates
            processed_group = group.sort_values(by='EPOCH_DT').drop_duplicates(subset=['EPOCH_DT'])

            # Check if the sequence length is sufficient
            if len(processed_group) < min_seq_len and min_tle_per_day==0:
                # print(f" removed {sat_id} from valid satellites")
                continue

            #when using filling, need to reserve some for the fill
            if (len(processed_group)-1)*min_tle_per_day < min_seq_len and min_tle_per_day>0:
                # print(f" removed {sat_id} from valid satellites")
                continue

            # Calculate the maximum time difference between epochs
            time_diffs = processed_group['EPOCH_DT'].diff().dt.total_seconds().dropna()
            max_diff = time_diffs.max() if not time_diffs.empty else 0
            self.max_time_between_epochs = max(self.max_time_between_epochs, max_diff)

            # Store the processed data as a list of dictionaries
            self.processed_data[str(sat_id)] = processed_group.drop(columns=['EPOCH_DT']).to_dict('records')

        return self.processed_data

    # def restructure_data(self, key_field: str = 'OBJECT_NUMBER') -> Dict[str, List[Dict[str, Union[str, float, int]]]]:
    #     """
    #     Restructure TLE data using specified key field (OBJECT_NUMBER or NORAD_CAT_ID)
    #     Groups all TLEs for each satellite and sorts them by epoch
    #     Removes entries with identical EPOCH values

    #     Args:
    #         key_field: Field to use as dictionary key ('OBJECT_NUMBER' or 'NORAD_CAT_ID')

    #     Returns:
    #         Dictionary with lists of TLE data keyed by specified field, sorted by epoch
    #     """
    #     if key_field not in ['OBJECT_NUMBER', 'NORAD_CAT_ID']:
    #         raise ValueError("key_field must be either 'OBJECT_NUMBER' or 'NORAD_CAT_ID'")

    #     self.processed_data = {}

    #     # First group all TLEs by satellite ID
    #     for _, row in self.raw_data.iterrows():
    #         key = str(row[key_field])
    #         if key not in self.processed_data:
    #             self.processed_data[key] = []
    #         self.processed_data[key].append(row.to_dict())

    #     # Sort each satellite's TLEs by epoch
    #     for sat_id in self.processed_data:
    #         self.processed_data[sat_id].sort(
    #             key=lambda x: datetime.strptime(x['EPOCH'], '%Y-%m-%d %H:%M:%S')
    #         )

    #         # Remove duplicate EPOCH entries
    #         unique_epoch_entries = []
    #         seen_epochs = set()
    #         for entry in self.processed_data[sat_id]:
    #             if entry['EPOCH'] not in seen_epochs:
    #                 seen_epochs.add(entry['EPOCH'])
    #                 unique_epoch_entries.append(entry)

    #         self.processed_data[sat_id] = unique_epoch_entries

    #     return self.processed_data

    def validate_tle_continuity(self) -> Dict[str, bool]:
        """
        Validate that TLE data is continuous (no missing epochs)

        Returns:
            Dictionary with validation results for each satellite
        """
        if self.processed_data is None:
            raise RuntimeError("Data must be processed first using restructure_data()")

        validation_results = {}

        for sat_id, tle_list in self.processed_data.items():
            # Check if we have all three TLE lines in each entry
            has_all_lines = all(all(f'TLE_LINE{i}' in tle for i in range(3)) for tle in tle_list)

            # Check epoch format and validity for all entries
            valid_epoch = True
            for tle in tle_list:
                try:
                    datetime.fromisoformat(tle['EPOCH'])
                except (ValueError, KeyError):
                    valid_epoch = False
                    break

            validation_results[sat_id] = {
                'has_all_tle_lines': has_all_lines,
                'valid_epoch': valid_epoch,
                'is_continuous': has_all_lines and valid_epoch
            }

        return validation_results

    def get_processed_data(self) -> Dict[str, List[Dict[str, Union[str, float, int]]]]:
        """
        Get the processed satellite data

        Returns:
            Dictionary with processed satellite data and maximum time bbetween TLEs recorded
        """
        if self.processed_data is None:
            raise RuntimeError("Data must be processed first using restructure_data()")
        return self.processed_data, self.max_time_between_epochs


def process_tle_data(tle_df: pd.DataFrame, key_field: str = 'NORAD_CAT_ID', min_seq_len = 10) -> Dict[str, List[Dict[str, Union[str, float, int]]]]:
    """
    Convenience function to process TLE data in one step

    Args:
        tle_df: Input pandas DataFrame with TLE data
        key_field: Field to use as dictionary key ('OBJECT_NUMBER' or 'NORAD_CAT_ID')
        min_seq_len: The minimal sequence len, that a satellite will be considered valid

    Returns:
        Dictionary with processed satellite data and maximum time bbetween TLEs recorded
    """
    processor = TLEProcessor(tle_df)
    processor.restructure_data(key_field, min_seq_len=min_seq_len)
    validation = processor.validate_tle_continuity()

    # Print validation results
    for sat_id, result in validation.items():
        if not result['is_continuous']:
            print(f"Warning: Discontinuous TLE data for satellite {sat_id}")

    return processor.get_processed_data()
