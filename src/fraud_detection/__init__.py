# Package for fraud detection modules

from .upimodule import detect_fraud as detect_upi_fraud
from .debitcardmodule import detect_fraud as detect_debitcard_fraud
from .creditcardmodule import detect_fraud as detect_creditcard_fraud
from .impsmodule import detect_fraud as detect_imps_fraud
