import cv2
import time
import numpy as np
import os
import psutil
import threading
import rasterio
from rasterio.windows import Window
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# --- CLASS MONITORING CPU & RAM (Untuk Analisis Mendalam) ---
class SystemMonitor:
    def __init__(self):
        self.keep_running = True
        self.cpu_records = []
        self.thread = None
        
    def _monitor(self):
        # Merekam penggunaan CPU secara berkala setiap 0.5 detik
        while self.keep_running:
            self.cpu_records.append(psutil.cpu_percent(interval=0.5))
            
    def start(self):
        self.keep_running = True
        self.cpu_records = []
        self.thread = threading.Thread(target=self._monitor)
        self.thread.start()
        
    def stop(self):
        self.keep_running = False
        if self.thread:
            self.thread.join()
        # Mengembalikan rata-rata dari seluruh rekaman CPU
        if len(self.cpu_records) == 0:
            return psutil.cpu_percent(interval=0.1)
        return np.mean(self.cpu_records)

# --- FUNGSI UTAMA PENGOLAHAN ---
def heavy_processing(img):
    cv2.setNumThreads(0) 
    result = img.astype(np.float64)
    for _ in range(50):  
        result = np.sin(result) ** 2 + np.cos(result) ** 2 + result
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
    return result.astype(np.uint8)

# --- FUNGSI WORKER UNTUK PARALEL (Menerapkan Tiling Asli) ---
def process_block(start_row, end_row, image_path, width):
    """Memproses potongan gambar tertentu tanpa memuat file utuh ke RAM"""
    cv2.setNumThreads(0)
    num_rows_to_read = end_row - start_row
    
    # Hanya membaca potongan (window) baris tertentu yang ditugaskan ke core ini
    with rasterio.open(image_path) as src:
        block = src.read(1, window=Window(0, start_row, width, num_rows_to_read))
        
    return heavy_processing(block)

# --- FUNGSI UNTUK SERIAL (Membaca Bertahap Juga Agar Tidak Crash) ---
def process_single_image_serial(image_path, height, width):
    """Memproses satu gambar utuh secara berurutan dengan I/O hemat RAM"""
    start_task = time.time()
    blocks = []
    
    # Supaya serial tidak crash di file 16GB, kita baca per blok 2000 baris secara bergantian
    chunk_size = 2000 
    rows = list(range(0, height, chunk_size))
    
    print(f"    -> Memproses {len(rows)} Blok secara Serial:")
    for start_row in tqdm(rows, desc="    Serial Progress"):
        end_row = min(start_row + chunk_size, height)
        num_rows_to_read = end_row - start_row
        
        with rasterio.open(image_path) as src:
            block = src.read(1, window=Window(0, start_row, width, num_rows_to_read))
        
        processed_block = heavy_processing(block)
        blocks.append(processed_block)
        
    result = cv2.vconcat(blocks)
    duration = time.time() - start_task
    return result, duration

def get_system_memory():
    return psutil.virtual_memory().used / (1024 * 1024)

# --- EKSEKUSI UTAMA ---
if __name__ == '__main__':
    # Ubah path di bawah ini sesuai letak file peta 16 GB atau 38 MB milikmu
    image_paths = ["dataset/Rencana HGU-2 Area-1-1.tif"]
    path = image_paths[0]

    if not os.path.exists(path):
        print(f"Gagal: File gambar '{path}' tidak ditemukan.")
        exit()

    print(f"=== EKSPERIMEN CITRA GEOSPATIAL (FORMAT TIFF - RESOLUSI ASLI) ===\n")
    
    # Ambil metadata dan resolusi gambar menggunakan rasterio (Sangat Hemat RAM)
    with rasterio.open(path) as src:
        height = src.height
        width = src.width
        profile = src.profile  # Menyimpan informasi koordinat asli peta
        
    print(f"Informasi Citra:")
    print(f"-> Resolusi: {width} x {height} pixel")
    print(f"-> Ukuran File Fisik: {os.path.getsize(path) / (1024**3):.2f} GB\n")

    monitor = SystemMonitor()

    # ==========================================
    # 1. PENDEKATAN SERIAL
    # ==========================================
    print("[1] Menjalankan Pendekatan Serial (1 Core)...")
    mem_before_s = get_system_memory()
    monitor.start()
    start_time_s = time.time()
    
    filename = os.path.basename(path)
    result_s, duration_s = process_single_image_serial(path, height, width)
    print(f"    -> [Serial] Gambar {filename} selesai diproses.")
        
    end_time_s = time.time()
    avg_cpu_s = monitor.stop()
    mem_after_s = get_system_memory()
    
    time_serial = end_time_s - start_time_s

    print("\n--- HASIL METRIK SERIAL ---")
    print(f"Waktu Pengukuran Total : {time_serial:.4f} detik")
    print(f"Rata-rata CPU Usage    : {avg_cpu_s:.2f} %")
    print(f"Lonjakan RAM           : {abs(mem_after_s - mem_before_s):.2f} MB\n")

    # ==========================================
    # 2. PENDEKATAN PARALEL (IMAGE PARTITIONING DENGAN TILING)
    # ==========================================
    logical_cores = psutil.cpu_count(logical=True)
    num_cores = logical_cores

    print(f"[2] Menjalankan Pendekatan Paralel ({num_cores} Core dengan Tiling Nyata)...")
    
    rows_per_core = height // num_cores
    
    mem_before_p = get_system_memory()
    monitor.start()
    start_time_p = time.time()
    
    # Membuka pool worker prosesor
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures_map = {}
        print(f"    -> Memproses {num_cores} Potongan Gambar secara Paralel:")
        
        for i in range(num_cores):
            start_row = i * rows_per_core
            end_row = (i + 1) * rows_per_core if i != num_cores - 1 else height
            
            # Setiap core hanya dikirimi instruksi koordinat baris (Bukan file utuh)
            future = executor.submit(process_block, start_row, end_row, path, width)
            futures_map[future] = i
            
        # Mengumpulkan hasil potongan raster dari setiap core dengan progress bar
        processed_blocks_map = {}
        for future in tqdm(as_completed(futures_map), total=num_cores, desc="    Parallel Progress"):
            idx = futures_map[future]
            processed_blocks_map[idx] = future.result()
            
        # Urutkan kembali sesuai urutannya
        processed_blocks = [processed_blocks_map[i] for i in range(num_cores)]
            
    # Menggabungkan kembali potongan gambar di memori menjadi satu kesatuan
    result_p = cv2.vconcat(processed_blocks)
    
    end_time_p = time.time()
    avg_cpu_p = monitor.stop()
    mem_after_p = get_system_memory()
    
    time_parallel = end_time_p - start_time_p

    print("\n--- HASIL METRIK PARALEL ---")
    print(f"Waktu Pengukuran Total : {time_parallel:.4f} brick/detik")
    print(f"Rata-rata CPU Usage    : {avg_cpu_p:.2f} %  <-- (Mendekati 80-100%)")
    print(f"Lonjakan RAM           : {abs(mem_after_p - mem_before_p):.2f} MB\n")
    
    # ==========================================
    # 3. KESIMPULAN & ANALISIS AKADEMIS
    # ==========================================
    speedup = time_serial / time_parallel
    efisiensi = (speedup / num_cores) * 100
    
    print("=== KESIMPULAN ANALISIS PERFORMA ===")
    print(f"1. Speedup (Percepatan) : {speedup:.2f}x Lebih Cepat")
    print(f"2. Efisiensi Core       : {efisiensi:.2f}%")
    print(f"3. Hasil Komparasi      : Metode Paralel {speedup:.2f}x lebih unggul dibanding Serial.")
    print("========================================")

    # ==========================================
    # 4. MENYIMPAN HASIL DAN MENJAGA KOORDINAT GEOSPATIAL
    # ==========================================
    print("\n[Mengekspor...] Menyimpan gambar. Harap tunggu...")
    
    # Menyiapkan konfigurasi metadata file keluaran baru
    profile.update(
        dtype=rasterio.uint8,
        count=1,            # 1 band/channel karena output berformat grayscale
        compress='lzw'      # Kompresi LZW agar output tidak membengkak sampai belasan GB
    )

    # Menulis file hasil pemrosesan paralel agar koordinat dari dosen tidak hilang
    output_filename = "hasil_paralel.tif"
    with rasterio.open(output_filename, "w", **profile) as dst:
        dst.write(result_p, 1)

    print(f"[Hore!] Hasil pengolahan dengan koordinat aman disimpan ke '{output_filename}'")
    print("Semua proses eksperimen selesai dengan sukses.")
    print("========================================")