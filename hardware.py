import os
import threading
import time
import cv2
import config

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


class RTSPCameraStream:
    def __init__(self, url=config.RTSP_URL):
        self.url = url
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                self.cap.open(self.url, cv2.CAP_FFMPEG)
                time.sleep(0.5)
                continue
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                self.cap.release()
                time.sleep(0.5)
                self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return False, None

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()


class SPIController:
    def __init__(self):
        self.spi = None
        self.has_spi = False
        try:
            import spidev
            self.spi = spidev.SpiDev()
            self.spi.open(config.SPI_BUS, config.SPI_DEVICE)
            self.spi.max_speed_hz = config.SPI_MAX_SPEED_HZ
            self.spi.mode = config.SPI_MODE
            self.has_spi = True
            print("Da ket noi phan cung SPI Jetson -> STM32 Bluepill!")
        except Exception:
            self.has_spi = False
            print("Che do chay Laptop: Mo phong xuat chuoi byte SPI ra man hinh.")

    @property
    def mode_tag(self):
        return "HW" if self.has_spi else "SIM"

    def send(self, byte_list):
        if self.has_spi and self.spi is not None:
            self.spi.xfer2(list(byte_list))

    def close(self):
        if self.has_spi and self.spi is not None:
            self.spi.close()
