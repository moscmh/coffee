# Add new coffee data to the dataset
from pathlib import Path
import time
import pandas as pd
import numpy as np
import sqlite3

def retrieve_data() -> pd.DataFrame:
    '''
    Retrieve the latest coffee data from the cleaned csv file.
    -----
    Parameters
    -----
        None

    Returns
    -----
        pd.DataFrame: A pandas DataFrame containing the cleaned coffee data.
    '''
    global script_dir
    script_dir = Path(__file__).parent
    global data_dir
    data_dir = script_dir.parent / "data"
    coffee = pd.read_csv(data_dir / 'coffee_v2.csv')
    return coffee

def add_data(data: pd.DataFrame) -> None:
    '''
    Add new coffee data to the latest cleaned dataset and save a copy in the backup folder.
    -----
    Parameters
    -----
        data (pd.DataFrame): A pandas DataFrame containing the new coffee data to be added.

    Returns
    -----
        None
    '''
    coffee = retrieve_data()
    data_ind = coffee.shape[0]
    coffee = pd.concat([coffee, data], ignore_index=True)

    coffee[['Date', 'DateRoast', 'DateOpen']] = coffee[['Date', 'DateRoast', 'DateOpen']].apply(pd.to_datetime)
    
    coffee.to_csv(data_dir / 'coffee_v2.csv', index=False)

    coffee.to_csv(data_dir / f'backup/coffee_{time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())}.csv', index=False)
    backup_dir = data_dir / 'backup'
    backup_files = sorted(backup_dir.glob('*.csv'))
    for file in backup_files[:-10]:
        file.unlink()

    print(coffee[data_ind:])
    
    conn = sqlite3.connect(script_dir.parent / "database.db")
    coffee[data_ind:].to_sql("coffee", conn, if_exists="append", index=False)
    print("Latest coffee records...")
    cur = conn.cursor()
    cur.execute("SELECT * FROM coffee ORDER BY Date DESC LIMIT 3")
    rows = cur.fetchall()
    for row in rows:
        print(row)
    conn.close()
    pass

def main():
    new_data = pd.DataFrame(
        {
            'Date': '2026-09-16',
            'Method': 'Filter',
            'Temperature': 19,
            'Humidity': 74,
            'Origin': 'Colombia',
            'Elevation': 1750,
            'Region': 'Popayan',
            'Process': 'Washed',
            'Varietal': 'Caturra',
            'Roast': 'Medium',
            'DateRoast': '2026-08-21',
            'DateOpen': '2026-09-01',
            'Size': 54,
            'Grind': 16,
            'WaterTemp': 95,
            'Time': 160,
            'Output': 240,
            'Note': '',
            'Score': 5
        },
        index=[0]
        )
    add_data(new_data)

if __name__ == "__main__":
    main()