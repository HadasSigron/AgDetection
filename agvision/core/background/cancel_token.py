# core/background/cancel_token.py
import threading

class CancelToken:
    """
    Cancelable flag/event abstraction.
    עטיפה סביב threading.Event — בטוח לשימוש בסביבת multi-thread.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        """
        מסמן שהריצה בוטלה.
        ניתן לקרוא מבחוץ (למשל מתוך UI או Worker אחר).
        """
        self._event.set()

    def is_set(self) -> bool:
        """
        מחזיר True אם הופעל ביטול.
        יש לקרוא מתוך הלולאות/חישובים ברצים.
        """
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """
        (לא חובה להשתמש) מאפשר לחכות עד שהביטול יופעל.
        שימושי אם רוצים לחכות לביטול עם timeout.
        """
        return self._event.wait(timeout)
