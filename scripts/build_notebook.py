"""Build and execute a self-contained Google Colab-ready submission notebook."""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebook.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def build_notebook() -> nbf.NotebookNode:
    cells = [
        markdown(
            """
            # Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

            **Nama:** Candra Charliansyah  
            **Email:** ccharliansyah@gmail.com  
            **ID Dicoding:** ccharliansyah

            Notebook ini mandiri dan siap dijalankan melalui **Runtime > Run all** di Google Colab.
            Dataset diunduh langsung dari repository Dicoding; tidak diperlukan upload dataset manual.
            """
        ),
        markdown(
            """
            ## Business Understanding

            Tingginya dropout mengurangi keberhasilan studi mahasiswa dan merugikan institusi.
            Jaya Jaya Institut memerlukan pemantauan outcome yang mudah dipahami dan peringatan
            dini yang dapat digunakan konselor sebelum mahasiswa benar-benar berhenti.

            ### Permasalahan Bisnis

            1. Berapa besar dropout dan kelompok mana yang memiliki tingkat dropout tertinggi?
            2. Apakah informasi pendaftaran dan semester pertama cukup untuk mengenali risiko?
            3. Bagaimana mengubah skor model menjadi prioritas pendampingan yang bertanggung jawab?

            ### Cakupan Proyek

            Analisis mencakup pengunduhan dan validasi data, EDA, rekayasa fitur deskriptif,
            perbandingan dua model, pemilihan threshold pada validation set, dan evaluasi pada
            test set terpisah. Prediksi disederhanakan menjadi `Dropout` vs `Non-dropout` sesuai
            kebutuhan early warning.
            """
        ),
        markdown(
            """
            ## Persiapan

            ### Menyiapkan library yang dibutuhkan

            Library berikut tersedia secara default di Google Colab. Jika environment lain belum
            memilikinya, jalankan `pip install pandas numpy scikit-learn matplotlib joblib`.
            """
        ),
        code(
            """
            import sys
            from pathlib import Path

            import joblib
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            from IPython.display import display
            from sklearn.base import clone
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import (
                ConfusionMatrixDisplay,
                accuracy_score,
                confusion_matrix,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler

            IN_COLAB = "google.colab" in sys.modules
            pd.set_option("display.max_columns", 50)
            print("Environment:", "Google Colab" if IN_COLAB else "Local/Jupyter")
            """
        ),
        markdown(
            """
            ### Mengunduh dataset langsung dari Dicoding

            Sumber utama adalah repository
            [Dicoding Academy - Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance).
            Sel berikut membaca URL raw GitHub secara langsung. Karena itu notebook tetap dapat
            dijalankan pada runtime Colab yang baru tanpa memasang Google Drive atau mengunggah CSV.
            """
        ),
        code(
            """
            DATA_URL = (
                "https://raw.githubusercontent.com/dicodingacademy/"
                "dicoding_dataset/main/students_performance/data.csv"
            )

            # pd.read_csv melakukan download langsung ke memori runtime Google Colab.
            df = pd.read_csv(DATA_URL, sep=";")

            expected_columns = 37
            assert df.shape[1] == expected_columns, "Skema dataset berubah; periksa sumber data."
            assert "Status" in df.columns, "Kolom target Status tidak ditemukan."
            print("Dataset berhasil diunduh dari:", DATA_URL)
            print(f"Dimensi data: {df.shape[0]:,} baris x {df.shape[1]:,} kolom")
            display(df.head())
            """
        ),
        markdown("## Data Understanding"),
        code(
            """
            quality = pd.DataFrame({
                "dtype": df.dtypes.astype(str),
                "missing": df.isna().sum(),
                "unique": df.nunique(),
            })
            print(f"Duplikat: {df.duplicated().sum():,}")
            print(f"Nilai kosong: {df.isna().sum().sum():,}")
            display(quality)
            """
        ),
        code(
            """
            status = df["Status"].value_counts()
            ordered_status = status.reindex(["Graduate", "Enrolled", "Dropout"])
            ax = ordered_status.plot(
                kind="bar", color=["#0F766E", "#E8A838", "#D95D5D"], figsize=(8, 4)
            )
            ax.set(title="Distribusi Status Mahasiswa", xlabel="", ylabel="Jumlah mahasiswa")
            ax.bar_label(ax.containers[0], padding=3)
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.show()
            display((status / len(df)).rename("proporsi").to_frame().style.format("{:.1%}"))
            """
        ),
        markdown(
            """
            Dataset memiliki tiga status: `Graduate`, `Enrolled`, dan `Dropout`. Karena tujuan bisnis
            adalah menemukan mahasiswa yang perlu dibantu, target model dibuat biner: `Dropout = 1`,
            sedangkan `Graduate` dan `Enrolled = 0`. Kelas tidak seimbang, sehingga recall dan F1
            dropout menjadi metrik utama selain ROC-AUC.
            """
        ),
        code(
            """
            dashboard_df = df.copy()
            dashboard_df["Dropout_flag"] = (dashboard_df["Status"] == "Dropout").astype(int)
            dashboard_df["Financial_risk"] = np.where(
                (dashboard_df["Debtor"] == 1) | (dashboard_df["Tuition_fees_up_to_date"] == 0),
                "At risk",
                "Stable",
            )
            enrolled_units = dashboard_df["Curricular_units_1st_sem_enrolled"].replace(0, np.nan)
            dashboard_df["First_semester_approval_rate"] = (
                dashboard_df["Curricular_units_1st_sem_approved"] / enrolled_units
            ).fillna(0).clip(0, 1)

            finance = dashboard_df.groupby("Financial_risk")["Dropout_flag"].agg(["mean", "count"])
            approval_group = pd.cut(
                dashboard_df["First_semester_approval_rate"],
                bins=[-0.01, 0.25, 0.5, 0.75, 1.0],
                labels=["0-25%", "26-50%", "51-75%", "76-100%"],
            )
            academic = dashboard_df.groupby(approval_group, observed=False)["Dropout_flag"].agg(
                ["mean", "count"]
            )

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            finance["mean"].plot(kind="bar", ax=axes[0], color=["#D95D5D", "#0F766E"])
            axes[0].set(title="Dropout menurut risiko finansial", xlabel="", ylabel="Dropout rate")
            axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            academic["mean"].plot(kind="bar", ax=axes[1], color="#2B8C84")
            axes[1].set(
                title="Dropout menurut approval semester 1",
                xlabel="Approval rate",
                ylabel="Dropout rate",
            )
            axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            plt.setp(axes[0].get_xticklabels(), rotation=0)
            plt.setp(axes[1].get_xticklabels(), rotation=0)
            plt.tight_layout()
            plt.show()
            display(finance.style.format({"mean": "{:.1%}"}))
            display(academic.style.format({"mean": "{:.1%}"}))
            """
        ),
        markdown(
            """
            ### EDA Tambahan 1 - Dropout menurut Program Studi

            Analisis ini mencari program studi yang membutuhkan prioritas intervensi. Agar rate
            tidak menyesatkan akibat sampel sangat kecil, hanya program dengan minimal 20 mahasiswa
            yang ditampilkan.
            """
        ),
        code(
            """
            COURSE_LABELS = {
                33: "Biofuel Production Technologies",
                171: "Animation and Multimedia Design",
                8014: "Social Service (evening)",
                9003: "Agronomy",
                9070: "Communication Design",
                9085: "Veterinary Nursing",
                9119: "Informatics Engineering",
                9130: "Equinculture",
                9147: "Management",
                9238: "Social Service",
                9254: "Tourism",
                9500: "Nursing",
                9556: "Oral Hygiene",
                9670: "Advertising and Marketing",
                9773: "Journalism and Communication",
                9853: "Basic Education",
                9991: "Management (evening)",
            }

            course_eda = dashboard_df.groupby("Course")["Dropout_flag"].agg(
                dropout_rate="mean", students="count"
            )
            course_eda = course_eda[course_eda["students"] >= 20].copy()
            course_eda["course_name"] = [COURSE_LABELS.get(code, str(code)) for code in course_eda.index]
            course_top10 = course_eda.nlargest(10, "dropout_rate").sort_values("dropout_rate")

            ax = course_top10.plot(
                kind="barh",
                x="course_name",
                y="dropout_rate",
                color="#D95D5D",
                legend=False,
                figsize=(10, 5),
            )
            ax.set(
                title="10 Program Studi dengan Dropout Rate Tertinggi",
                xlabel="Dropout rate",
                ylabel="",
            )
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            ax.grid(axis="x", alpha=0.2)
            plt.tight_layout()
            plt.show()
            display(
                course_top10[["course_name", "dropout_rate", "students"]]
                .sort_values("dropout_rate", ascending=False)
                .style.format({"dropout_rate": "{:.1%}"})
            )
            """
        ),
        markdown(
            """
            **Insight:** Equinculture, Informatics Engineering, dan Management kelas malam berada
            pada kelompok dropout tertinggi. Institusi dapat mengaudit beban studi, jadwal, dan
            dukungan akademik pada program-program tersebut sebelum memperluas intervensi.
            """
        ),
        markdown(
            """
            ### EDA Tambahan 2 - Dropout menurut Kelompok Usia

            Segmentasi usia membantu institusi menyesuaikan bentuk pendampingan bagi mahasiswa
            usia tradisional dan mahasiswa dewasa yang mungkin memiliki tanggung jawab tambahan.
            """
        ),
        code(
            """
            dashboard_df["Age_group"] = pd.cut(
                dashboard_df["Age_at_enrollment"],
                bins=[16, 20, 25, 30, 40, np.inf],
                labels=["<=20", "21-25", "26-30", "31-40", ">40"],
                include_lowest=True,
            )
            age_eda = dashboard_df.groupby("Age_group", observed=False)["Dropout_flag"].agg(
                dropout_rate="mean", students="count"
            )

            ax = age_eda["dropout_rate"].plot(
                kind="bar", color="#2B8C84", figsize=(9, 4), rot=0
            )
            ax.set(
                title="Dropout Rate menurut Usia saat Masuk",
                xlabel="Kelompok usia",
                ylabel="Dropout rate",
            )
            ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            ax.grid(axis="y", alpha=0.2)
            for container in ax.containers:
                ax.bar_label(container, labels=[f"{value:.1%}" for value in age_eda["dropout_rate"]])
            plt.tight_layout()
            plt.show()
            display(age_eda.style.format({"dropout_rate": "{:.1%}"}))
            """
        ),
        markdown(
            """
            **Insight:** dropout meningkat pada kelompok usia masuk yang lebih dewasa. Pendampingan
            untuk kelompok ini sebaiknya mempertimbangkan fleksibilitas jadwal, pekerjaan, keluarga,
            dan akses dukungan finansial; usia tidak boleh digunakan sebagai dasar penolakan layanan.
            """
        ),
        markdown(
            """
            ## Data Preparation / Preprocessing

            Hanya fitur yang diketahui saat pendaftaran atau akhir semester pertama yang dipakai.
            Fitur semester kedua sengaja dikeluarkan agar peringatan tidak terlambat dan untuk
            mengurangi risiko kebocoran outcome. Data dibagi secara stratified menjadi train 70%,
            validation 15%, dan test 15%. Imputasi dan standardisasi ditempatkan di dalam pipeline.
            """
        ),
        code(
            """
            FEATURES = [
                "Age_at_enrollment",
                "Admission_grade",
                "Previous_qualification_grade",
                "Application_order",
                "Daytime_evening_attendance",
                "Displaced",
                "Educational_special_needs",
                "Debtor",
                "Tuition_fees_up_to_date",
                "Gender",
                "Scholarship_holder",
                "Curricular_units_1st_sem_enrolled",
                "Curricular_units_1st_sem_evaluations",
                "Curricular_units_1st_sem_approved",
                "Curricular_units_1st_sem_grade",
                "Curricular_units_1st_sem_without_evaluations",
            ]

            X = df[FEATURES].copy()
            y = (df["Status"] == "Dropout").astype(int)

            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.30, stratify=y, random_state=42
            )
            X_validation, X_test, y_validation, y_test = train_test_split(
                X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
            )
            print({
                "train": len(X_train),
                "validation": len(X_validation),
                "test": len(X_test),
                "dropout_rate": f"{y.mean():.1%}",
            })
            """
        ),
        markdown(
            """
            ## Modeling

            Logistic Regression digunakan sebagai baseline linear, sedangkan Random Forest menangkap
            hubungan non-linear. Keduanya menggunakan penyeimbangan kelas. Threshold dipilih pada
            validation set berdasarkan F1 dropout; test set tidak digunakan sampai evaluasi final.
            """
        ),
        code(
            """
            def metric_dict(y_true, probabilities, threshold):
                predictions = (probabilities >= threshold).astype(int)
                return {
                    "accuracy": accuracy_score(y_true, predictions),
                    "precision_dropout": precision_score(y_true, predictions, zero_division=0),
                    "recall_dropout": recall_score(y_true, predictions, zero_division=0),
                    "f1_dropout": f1_score(y_true, predictions, zero_division=0),
                    "roc_auc": roc_auc_score(y_true, probabilities),
                    "confusion_matrix": confusion_matrix(
                        y_true, predictions, labels=[0, 1]
                    ).tolist(),
                }


            def choose_threshold(y_true, probabilities):
                candidates = np.arange(0.20, 0.71, 0.01)
                scored = [
                    (f1_score(y_true, probabilities >= threshold, zero_division=0), threshold)
                    for threshold in candidates
                ]
                return float(max(scored, key=lambda value: (value[0], -value[1]))[1])


            candidates = {
                "Logistic Regression": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=42
                    )),
                ]),
                "Random Forest": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("classifier", RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    )),
                ]),
            }

            validation_results = {}
            for name, candidate in candidates.items():
                fitted = clone(candidate).fit(X_train, y_train)
                probabilities = fitted.predict_proba(X_validation)[:, 1]
                threshold = choose_threshold(y_validation, probabilities)
                validation_results[name] = {
                    **metric_dict(y_validation, probabilities, threshold),
                    "threshold": threshold,
                }

            validation_table = pd.DataFrame(validation_results).T[
                ["threshold", "accuracy", "precision_dropout", "recall_dropout", "f1_dropout", "roc_auc"]
            ]
            display(validation_table.style.format("{:.3f}"))

            selected_name = max(
                validation_results,
                key=lambda name: (
                    validation_results[name]["f1_dropout"],
                    validation_results[name]["recall_dropout"],
                ),
            )
            selected_threshold = validation_results[selected_name]["threshold"]
            print("Model terpilih:", selected_name)
            print(f"Threshold terpilih: {selected_threshold:.2f}")
            """
        ),
        markdown("## Evaluation"),
        code(
            """
            X_train_final = pd.concat([X_train, X_validation])
            y_train_final = pd.concat([y_train, y_validation])
            final_model = clone(candidates[selected_name]).fit(X_train_final, y_train_final)

            test_probabilities = final_model.predict_proba(X_test)[:, 1]
            test_metrics = metric_dict(y_test, test_probabilities, selected_threshold)
            display(pd.Series(
                {key: value for key, value in test_metrics.items() if key != "confusion_matrix"},
                name="test",
            ))

            matrix = np.asarray(test_metrics["confusion_matrix"])
            ConfusionMatrixDisplay(
                matrix, display_labels=["Non-dropout", "Dropout"]
            ).plot(cmap="BuGn", colorbar=False)
            plt.title("Confusion Matrix - Test Set")
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            classifier = final_model.named_steps["classifier"]
            if hasattr(classifier, "feature_importances_"):
                importance_values = classifier.feature_importances_
            else:
                importance_values = np.abs(classifier.coef_[0])

            importance = pd.Series(
                importance_values, index=FEATURES, name="importance"
            ).sort_values().tail(10)
            ax = importance.plot(kind="barh", color="#0F766E", figsize=(8, 5))
            ax.set(title=f"10 Fitur Terpenting - {selected_name}", xlabel="Importance", ylabel="")
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ### Opsional: menyimpan model di Google Colab

            Sel berikut menyimpan pipeline dan konfigurasinya ke `/content/dropout_model_colab.joblib`
            ketika notebook dijalankan di Colab. File dapat diunduh dari panel **Files** Colab.
            """
        ),
        code(
            """
            model_bundle = {
                "pipeline": final_model,
                "features": FEATURES,
                "threshold": selected_threshold,
                "label": "Dropout",
            }

            if IN_COLAB:
                artifact_path = Path("/content/dropout_model_colab.joblib")
                joblib.dump(model_bundle, artifact_path)
                print("Model tersimpan di:", artifact_path)
            else:
                print("Penyimpanan dilewati di luar Colab agar artefak proyek tidak tertimpa.")
            """
        ),
        markdown(
            """
            ## Conclusion

            Dropout mencakup **32,1%** dari 4.424 mahasiswa. Kelompok dengan risiko finansial memiliki
            dropout sekitar **70,6%**, dibandingkan **23,8%** pada kelompok stabil. Mahasiswa dengan
            approval mata kuliah semester pertama di bawah 50% memiliki dropout sekitar **77,4%**.

            Model Random Forest mencapai **ROC-AUC 0,899**, **recall dropout 82,6%**, dan **F1 dropout
            76,4%** pada test set terpisah. Dari 213 mahasiswa dropout di test set, model menemukan 176
            dan melewatkan 37. Terdapat 72 false positive, sehingga skor harus dipakai sebagai alat
            triase dan selalu ditinjau oleh konselor.

            ## Rekomendasi Action Items

            1. Hubungi mahasiswa berisiko tinggi maksimal dua hari kerja setelah skor diperbarui.
            2. Tawarkan skema pembayaran, konseling finansial, dan informasi beasiswa untuk mahasiswa bertunggakan.
            3. Sediakan tutoring ketika approval semester pertama di bawah 50% atau banyak mata kuliah tanpa evaluasi.
            4. Pantau recall, precision, dan perbedaan performa antarkelompok setiap semester.
            5. Latih ulang model minimal setiap tahun akademik atau ketika distribusi data berubah.
            """
        ),
    ]

    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}
    notebook.metadata.colab = {
        "name": "notebook.ipynb",
        "provenance": [],
    }
    return notebook


def main() -> None:
    notebook = build_notebook()
    client = NotebookClient(
        notebook,
        timeout=240,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    try:
        client.execute()
    except CellExecutionError:
        nbf.write(notebook, OUTPUT)
        raise
    nbf.write(notebook, OUTPUT)
    print(f"Colab-ready notebook executed and saved to {OUTPUT}")


if __name__ == "__main__":
    main()
