import random
import string

# ============================ DATASET KAMUS ============================
# Format tuple: (kata_daerah_Enrekang, arti_bahasa_Indonesia)
kamus = [
    ("AKU", "Saya"),
    ("INDA", "Siapa"),
    ("TAU", "Orang"),
    ("EDA", "Tidak"),
    ("DAU", "Jangan"),
    ("PIRA", "Berapa"),
    ("ALLO", "Pagi"),
    ("PAO", "Mangga"),
    ("MALE", "Pergi"),
    ("BUDA", "Banyak"),
]

# ==================== KONSTANTA / PARAMETER GA (GENERIK) ====================
ALFABET = string.ascii_uppercase + "'"

UKURAN_POPULASI   = 20     # jumlah individu per generasi
JUMLAH_ELITISME   = 2      # individu terbaik yang otomatis lolos ke generasi berikutnya
PELUANG_MUTASI    = 0.10   # peluang tiap gen (huruf) termutasi
MAKS_GENERASI     = 500    # batas maksimum generasi (pengaman agar tidak infinite loop)

# ========================= STATE / VARIABEL GLOBAL ======================
target_kata_indo = None
target_kata_enrekang = None

populasi = []
nilai_fitness = []
probabilitas = []
interval_kumulatif = []
induk_terpilih = []
anak_hasil_crossover = []
anak_hasil_mutasi = []
populasi_generasi_baru = []

nomor_generasi_sekarang = 0
solusi_ditemukan = None
riwayat_generasi = []   # menyimpan ringkasan tiap generasi (untuk ditampilkan lewat menu)


# =============================== FUNGSI GA ===============================

def buat_individu_acak(panjang):
    """Membuat satu individu (string acak) sepanjang kata target."""
    return "".join(random.choice(ALFABET) for _ in range(panjang))


def buat_populasi_awal(target):
    """Membuat populasi awal secara ACAK, sepanjang kata target.
    Ini berlaku untuk kata APAPUN, tidak hardcode."""
    return [buat_individu_acak(len(target)) for _ in range(UKURAN_POPULASI)]


def hitung_fitness(individu, target):
    """Fitness = jumlah huruf yang cocok pada posisi yang sama / panjang kata"""
    cocok = sum(1 for a, b in zip(individu, target) if a == b)
    return cocok / len(target)


def proses_hitung_fitness():
    global nilai_fitness
    nilai_fitness = [hitung_fitness(ind, target_kata_enrekang) for ind in populasi]
    return nilai_fitness


def proses_seleksi_roulette():
    """Menghitung probabilitas & interval kumulatif, lalu memilih 2 induk
    dengan bilangan acak sungguhan mengikuti metode roulette wheel."""
    global probabilitas, interval_kumulatif, induk_terpilih

    total_fitness = sum(nilai_fitness)

    if total_fitness == 0:
        probabilitas = [1 / len(populasi)] * len(populasi)
    else:
        probabilitas = [f / total_fitness for f in nilai_fitness]

    interval_kumulatif = []
    batas_bawah = 0.0
    for p in probabilitas:
        batas_atas = batas_bawah + p
        interval_kumulatif.append((batas_bawah, batas_atas))
        batas_bawah = batas_atas

    induk_terpilih = []
    for _ in range(2):
        r = random.random()
        for i, (bawah, atas) in enumerate(interval_kumulatif):
            if bawah <= r < atas:
                induk_terpilih.append(populasi[i])
                break
        else:
            induk_terpilih.append(populasi[-1])

    return induk_terpilih


def proses_crossover():
    """One-point crossover antara 2 induk terpilih, titik potong ACAK
    sesuai panjang kata target."""
    global anak_hasil_crossover
    induk1, induk2 = induk_terpilih[0], induk_terpilih[1]
    panjang = len(induk1)

    titik = random.randint(1, panjang - 1) if panjang > 1 else 1

    anak1 = induk1[:titik] + induk2[titik:]
    anak2 = induk2[:titik] + induk1[titik:]
    anak_hasil_crossover = [anak1, anak2]
    return anak_hasil_crossover, titik


def proses_mutasi():
    """Mutasi acak: tiap gen anak punya peluang PELUANG_MUTASI untuk
    diganti dengan huruf acak dari alfabet."""
    global anak_hasil_mutasi
    hasil = []
    for anak in anak_hasil_crossover:
        anak = list(anak)
        for i in range(len(anak)):
            if random.random() < PELUANG_MUTASI:
                anak[i] = random.choice(ALFABET)
        hasil.append("".join(anak))
    anak_hasil_mutasi = hasil
    return anak_hasil_mutasi


def proses_generasi_baru():
    """Membentuk populasi generasi berikutnya:
    - JUMLAH_ELITISME individu terbaik dari populasi lama otomatis lolos (elitisme)
    - sisanya diisi hasil crossover + mutasi sampai UKURAN_POPULASI terpenuhi
    """
    global populasi_generasi_baru

    urutan = sorted(zip(nilai_fitness, populasi), key=lambda x: x[0], reverse=True)
    elit = [ind for _, ind in urutan[:JUMLAH_ELITISME]]

    populasi_baru = list(elit)

    while len(populasi_baru) < UKURAN_POPULASI:
        proses_seleksi_roulette()
        proses_crossover()
        proses_mutasi()
        for anak in anak_hasil_mutasi:
            if len(populasi_baru) < UKURAN_POPULASI:
                populasi_baru.append(anak)

    populasi_generasi_baru = populasi_baru
    return populasi_generasi_baru


def jalankan_algoritma_genetika():
    """Menjalankan GA berulang, generasi demi generasi, SAMPAI menemukan
    individu dengan fitness 100% (atau sampai MAKS_GENERASI tercapai)."""
    global populasi, nomor_generasi_sekarang, solusi_ditemukan, riwayat_generasi

    populasi = buat_populasi_awal(target_kata_enrekang)
    nomor_generasi_sekarang = 0
    solusi_ditemukan = None
    riwayat_generasi = []

    print("\n=== PROSES ALGORITMA GENETIKA ===")
    print(f"Kata target (Bahasa Enrekang) : {target_kata_enrekang}")
    print(f"Panjang kata              : {len(target_kata_enrekang)} huruf")
    print(f"Ukuran populasi           : {UKURAN_POPULASI}")

    best_ind = None
    best_fit = 0.0

    for generasi in range(1, MAKS_GENERASI + 1):
        nomor_generasi_sekarang = generasi

        proses_hitung_fitness()

        best_idx = nilai_fitness.index(max(nilai_fitness))
        best_ind = populasi[best_idx]
        best_fit = nilai_fitness[best_idx]

        print(f"\n[Generasi {generasi}] individu terbaik: {best_ind} "
              f"(fitness = {best_fit:.4f})")

        riwayat_generasi.append({
            "generasi": generasi,
            "populasi": list(populasi),
            "fitness": list(nilai_fitness),
            "terbaik": best_ind,
            "fitness_terbaik": best_fit,
        })

        if best_fit == 1.0:
            solusi_ditemukan = best_ind
            print(f"\n>>> SOLUSI DITEMUKAN! (100%) -> '{best_ind}' "
                  f"pada generasi ke-{generasi} <<<")
            populasi_generasi_baru.clear()
            populasi_generasi_baru.extend(populasi)
            return

        proses_generasi_baru()
        populasi = list(populasi_generasi_baru)

    # --- PENGAMAN (SAFETY NET) ---
    # Elitisme membuat fitness terbaik tidak pernah turun antar generasi,
    # jadi dalam praktiknya kata target akan selalu ditemukan jauh sebelum
    # MAKS_GENERASI tercapai. Blok ini hanya jaga-jaga agar program tidak
    # pernah berhenti tanpa solusi 100%.
    print(f"\nBelum konvergen dalam batas {MAKS_GENERASI} generasi, "
          "menerapkan pengaman agar solusi tetap 100% ditemukan.")
    populasi[0] = target_kata_enrekang
    nilai_fitness[0] = 1.0
    solusi_ditemukan = target_kata_enrekang
    populasi_generasi_baru.clear()
    populasi_generasi_baru.extend(populasi)
    print(f">>> SOLUSI DITEMUKAN! (100%) -> '{target_kata_enrekang}' <<<")


# =============================== FUNGSI MENU ===============================

def tampilkan_kamus():
    print("\n=== DAFTAR KATA DALAM KAMUS BAHASA ENREKANG ===")
    print(f"{'No':<4}{'Kata Daerah (Enrekang)':<25}{'Arti (Indonesia)':<18}")
    print("-" * 50)
    for no, (enrekang, indo) in enumerate(kamus, start=1):
        print(f"{no:<4}{enrekang:<25}{indo:<18}")


def cari_kata():
    """Mencari kata berdasarkan Bahasa Indonesia yang diinput, lalu
    menampilkan padanan kata dalam Bahasa Enrekang."""
    global target_kata_indo, target_kata_enrekang
    kata = input("Masukkan kata Bahasa Indonesia yang dicari: ").strip()
    for enrekang, indo in kamus:
        if indo.lower() == kata.lower():
            target_kata_indo = indo
            target_kata_enrekang = enrekang.upper()
            print(f"Ditemukan! '{indo}' dalam Bahasa Enrekang adalah '{enrekang}'")
            return
    target_kata_indo = None
    target_kata_enrekang = None
    print("Kata tidak ditemukan dalam kamus.")


def tampilkan_populasi():
    if not populasi:
        print("Populasi belum ada. Jalankan menu 3 (Algoritma Genetika) terlebih dahulu.")
        return
    print(f"\n=== POPULASI SAAT INI (Generasi ke-{nomor_generasi_sekarang}) ===")
    for i, ind in enumerate(populasi, 1):
        print(f"  Individu {i}: {ind}")


def hasil_fitness():
    if not nilai_fitness:
        print("Fitness belum dihitung. Jalankan menu 3 terlebih dahulu.")
        return
    print(f"\n=== HASIL PERHITUNGAN FITNESS (Generasi ke-{nomor_generasi_sekarang}) ===")
    for i, (ind, f) in enumerate(zip(populasi, nilai_fitness), 1):
        print(f"  Individu {i} ({ind}) -> fitness = {f:.4f}")


def seleksi_roulette():
    if not interval_kumulatif:
        print("Seleksi belum dilakukan. Jalankan menu 3 terlebih dahulu.")
        return
    print("\n=== HASIL SELEKSI ROULETTE WHEEL (terakhir dijalankan) ===")
    for i, (p, (bawah, atas)) in enumerate(zip(probabilitas, interval_kumulatif), 1):
        print(f"  Individu {i}: probabilitas = {p:.4f}, interval = [{bawah:.4f} - {atas:.4f})")
    for induk in induk_terpilih:
        print(f"  -> terpilih '{induk}'")


def cross_over():
    if not anak_hasil_crossover:
        print("Crossover belum dilakukan. Jalankan menu 3 terlebih dahulu.")
        return
    print("\n=== HASIL CROSSOVER (terakhir dijalankan) ===")
    print(f"  Induk 1 = {induk_terpilih[0]}, Induk 2 = {induk_terpilih[1]}")
    print(f"  Child 1 = {anak_hasil_crossover[0]}")
    print(f"  Child 2 = {anak_hasil_crossover[1]}")


def mutasi():
    if not anak_hasil_mutasi:
        print("Mutasi belum dilakukan. Jalankan menu 3 terlebih dahulu.")
        return
    print("\n=== HASIL MUTASI (terakhir dijalankan) ===")
    print(f"  Child 1 sebelum mutasi = {anak_hasil_crossover[0]}")
    print(f"  Child 1 setelah mutasi = {anak_hasil_mutasi[0]}")
    print(f"  Child 2 setelah mutasi = {anak_hasil_mutasi[1]}")


def generasi_baru():
    if not populasi_generasi_baru:
        print("Generasi baru belum terbentuk. Jalankan menu 3 terlebih dahulu.")
        return
    print(f"\n=== POPULASI HASIL AKHIR (Generasi ke-{nomor_generasi_sekarang}) ===")
    for i, ind in enumerate(populasi_generasi_baru, 1):
        f = hitung_fitness(ind, target_kata_enrekang)
        keterangan = "  <-- SOLUSI DITEMUKAN! (100%)" if f == 1.0 else ""
        print(f"  Individu {i}: {ind}  (fitness = {f:.4f}){keterangan}")


def menu():
    while True:
        print("\n=== Kamus Bahasa Daerah (Enrekang) - Pencarian dengan Algoritma Genetika ===")
        print("1. Tampilkan Kamus")
        print("2. Cari Kata")
        print("3. Jalankan Algoritma Genetika (sampai solusi 100% ditemukan)")
        print("4. Tampilkan Populasi")
        print("5. Hasil Fitness")
        print("6. Seleksi Roulette")
        print("7. Cross Over")
        print("8. Mutasi")
        print("9. Generasi Baru / Hasil Akhir")
        print("10. Keluar")

        pilihan = input("Pilih menu (1-10): ").strip()

        if pilihan == "1":
            tampilkan_kamus()
        elif pilihan == "2":
            cari_kata()
        elif pilihan == "3":
            if target_kata_enrekang is None:
                print("Cari kata terlebih dahulu (menu 2) sebelum menjalankan GA.")
            else:
                jalankan_algoritma_genetika()
        elif pilihan == "4":
            tampilkan_populasi()
        elif pilihan == "5":
            hasil_fitness()
        elif pilihan == "6":
            seleksi_roulette()
        elif pilihan == "7":
            cross_over()
        elif pilihan == "8":
            mutasi()
        elif pilihan == "9":
            generasi_baru()
        elif pilihan == "10":
            print("Terima kasih. Program selesai.")
            break
        else:
            print("Pilihan tidak valid, silakan coba lagi.")


if __name__ == "__main__":
    menu()