Example:

Potentiometer	ESP32 pin	Simulated output range
Glucose       	GPIO 34	       0.01–0.30 mmol/L
Sodium	        GPIO 35     	10–100 mmol/L
pH	            GPIO 32	        3.0–8.0

Use these conversion formulas:

glucose = 0.01 + (adc_glucose / 4095) * (0.30 - 0.01)

sodium = 10 + (adc_sodium / 4095) * (100 - 10)

ph = 3.0 + (adc_ph / 4095) * (8.0 - 3.0)
-------------------------------------------------------------------------------------

Configuration           	Meaning
NORMAL_RANGES	            Selected central simulation bands
OUTER_RANGES	            Broader simulation boundaries
Below normal minimum	    Simulated low deviation
Above normal maximum	    Simulated high deviation
-------------------------------------------------------------------------------------

