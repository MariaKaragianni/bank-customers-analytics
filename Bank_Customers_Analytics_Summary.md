# Bank Customers Analytics & Retention Prediction

# Project Objective
Το project έχει ως στόχο την ανάλυση και πρόβλεψη της αποδοχής ενός προωθητικού προϊόντος καταθέσεων από πελάτες μιας τράπεζας,  
με βάση δημογραφικά και συμπεριφορικά χαρακτηριστικά (ηλικία, επάγγελμα, προηγούμενη επικοινωνία, οικονομικά στοιχεία κ.λπ.).

# Dataset Information
Πηγή: Bank Marketing Dataset (Kaggle — `marketing-data.csv`)
Μέγεθος: 11,162 εγγραφές × 17 στήλες  
Target: `deposit` (αν ο πελάτης αποδέχθηκε το προϊόν — yes/no)  
Τύποι δεδομένων:  
  - 7 αριθμητικές στήλες (π.χ. `age`, `balance`, `duration`, `campaign`)  
  - 10 κατηγορικές στήλες (π.χ. `job`, `education`, `month`, `poutcome`)

# Exploratory Data Analysis (EDA)
Κατά το στάδιο EDA πραγματοποιήθηκαν τα εξής:

- Έλεγχος πληρότητας (δεν υπάρχουν missing values).  
- Κατανομή του target:  
  - `yes`: 47.4%  
  - `no`: 52.6%  
- Ανάλυση αριθμητικών χαρακτηριστικών:  
  - Ο μέσος όρος ηλικίας είναι ~41 έτη.  
  - Το `duration` (διάρκεια κλήσης) παρουσιάζει έντονη θετική συσχέτιση με την αποδοχή προσφοράς.  
- Ανάλυση κατηγορικών:  
  - Πελάτες με `poutcome = success` έχουν σημαντικά υψηλότερα ποσοστά αποδοχής.  
  - Η επικοινωνία μέσω `cellular` είναι πιο αποτελεσματική.  
  - Οι μήνες Μάρτιος και Οκτώβριος παρουσιάζουν αυξημένα ποσοστά “yes”.

# Predictive Modeling
- Χρησιμοποιήθηκε Logistic Regression ως baseline μοντέλο.  
- Εφαρμόστηκε One-Hot Encoding για κατηγορικές μεταβλητές και train/test split 80-20.  
- Η εκπαίδευση έγινε με πλήρη `scikit-learn pipeline`.

Αποτελέσματα:
| Metric | Score |
|:--|:--:|
| Accuracy | ~0.88 |
| Precision (yes) | ~0.86 |
| Recall (yes) | ~0.83 |
| ROC AUC | 0.90  |

Το μοντέλο επιτυγχάνει πολύ καλή διακριτική ικανότητα (ROC AUC = 0.90),  
υποδεικνύοντας υψηλή αξιοπιστία στην πρόβλεψη πελατών που πιθανόν θα αποδεχθούν το προϊόν.

# Feature Importance (Top Factors)
| Feature | Επίδραση στην πιθανότητα “yes” |
|:--|:--|
| `poutcome_success` | Πολύ αυξημένη πιθανότητα αποδοχής |
| `duration` | Μακρύτερες συνομιλίες → υψηλότερη πιθανότητα |
| `contact_cellular` | Θετική επίδραση σε σχέση με `unknown` |
| `month_mar`, `month_oct` |  Καμπάνιες σε αυτούς τους μήνες έχουν υψηλότερη επιτυχία |
| `loan_yes`, `housing_yes` | Μειώνουν την πιθανότητα αποδοχής |
| `job_blue-collar`, `education_primary` | Χαμηλότερα ποσοστά αποδοχής |

Συμπέρασμα:  
Η επιτυχία προηγούμενων καμπανιών, η ποιότητα επικοινωνίας και ο χρόνος επαφής είναι οι ισχυρότεροι δείκτες θετικής ανταπόκρισης.

# Model Export & Reusability
- Το pipeline (preprocessing + μοντέλο) αποθηκεύτηκε σε:  
  `artifacts/bank_model_baseline.pkl`
- Οι προβλέψεις test set εξήχθησαν σε:  
  `outputs/predictions_baseline.csv`
- Οι σημαντικότερες μεταβλητές αποθηκεύτηκαν σε:  
  `outputs/feature_importance_logreg.csv`

Το μοντέλο μπορεί να φορτωθεί και να εφαρμοστεί σε νέα δεδομένα:
```python
import joblib
pipe = joblib.load("artifacts/bank_model_baseline.pkl")
proba = pipe.predict_proba(new_df)[:, 1]
