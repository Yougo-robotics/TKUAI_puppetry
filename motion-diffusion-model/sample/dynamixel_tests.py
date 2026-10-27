import os
import sys
from dynamixel_sdk import *  # Uses Dynamixel SDK library

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
# Select your port. 
# Windows: 'COM3', 'COM4', etc.
# Linux:   '/dev/ttyUSB0', '/dev/ttyACM0', etc.
# Mac:     '/dev/tty.usbserial-*'
DEVICENAME = '/dev/ttyUSB0' 

# List of baudrates to scan. 
# 57600 is the factory default for most X-series.
# 1000000 is common for high-performance configs and older AX/MX series.
BAUDRATES_TO_SCAN = [57600, 1000000, 115200, 2000000, 3000000, 4000000, 9600]

# Protocol version to scan. 
# 2.0 is for X, P, and PRO series (Supports fast Broadcast Ping).
# 1.0 is for older AX, RX, EX, MX series (Requires slow individual pinging).
PROTOCOL_VERSION = 2.0 

# If you are using Protocol 1.0, Broadcast Ping is not supported.
# Set this to True to brute-force scan IDs 0-252 (Slow but necessary for Protocol 1.0)
SCAN_LEGACY_PROTOCOL_1 = False 

# ------------------------------------------------------------------------------
# SCANNING LOGIC
# ------------------------------------------------------------------------------

def main():
    print(f"Checking port: {DEVICENAME}")
    
    # Initialize PortHandler
    portHandler = PortHandler(DEVICENAME)

    # Initialize PacketHandler
    # Note: If scanning both protocols, you theoretically need two packet handlers,
    # but we will instantiate them as needed inside the loop if we were getting fancy.
    # For now, we stick to the configured version.
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    # Open port
    if not portHandler.openPort():
        print(f"[-] Failed to open the port {DEVICENAME}")
        print("    Check your connection, permissions, or if the port is busy.")
        input("Press any key to terminate...")
        return

    print(f"[+] Succeeded to open the port {DEVICENAME}")
    print("=======================================================")
    print(f"Scanning for Protocol {PROTOCOL_VERSION} motors...")
    print("=======================================================")

    found_motors = []

    for baud in BAUDRATES_TO_SCAN:
        print(f"\n[+] Checking Baud Rate: {baud}...")

        # Change baudrate
        if not portHandler.setBaudRate(baud):
            print(f"    [-] Failed to change the baudrate to {baud}")
            continue
        
        # ---------------------------------------------------
        # METHOD A: Broadcast Ping (Protocol 2.0 Only)
        # ---------------------------------------------------
        if PROTOCOL_VERSION == 2.0:
            # Try to broadcast ping the Dynamixel
            dxl_data_list, dxl_comm_result = packetHandler.broadcastPing(portHandler)
            
            if dxl_comm_result != COMM_SUCCESS:
                # If broadcast fails (often means no motors responded), print nothing or debug info
                # print("    %s" % packetHandler.getTxRxResult(dxl_comm_result))
                print(f"    No response on {baud}")
            else:
                print(f"    >>> FOUND {len(dxl_data_list)} MOTORS on {baud} bps! <<<")
                for dxl_id in dxl_data_list:
                    model_number = dxl_data_list[dxl_id][0]
                    # Firmware version is index 2, but let's just stick to ID and Model
                    print(f"        [ID:{dxl_id:03d}] Model No : {model_number}")
                    found_motors.append((baud, dxl_id, model_number))

        # ---------------------------------------------------
        # METHOD B: Loop Ping (Protocol 1.0 or fallback)
        # ---------------------------------------------------
        elif SCAN_LEGACY_PROTOCOL_1 or PROTOCOL_VERSION == 1.0:
            # Protocol 1.0 does not support Broadcast Ping to discover IDs.
            # We must ping them one by one.
            print("    [Legacy Scan] Pinging IDs 0 to 20 (Adjust range in code if needed)...")
            
            # Scanning all 253 IDs is very slow, so we limit to 0-25 by default for the demo.
            # Change range(253) to scan everything.
            for dxl_id in range(25): 
                model_number, dxl_comm_result, dxl_error = packetHandler.ping(portHandler, dxl_id)
                if dxl_comm_result == COMM_SUCCESS:
                    print(f"        [ID:{dxl_id:03d}] Model No : {model_number}")
                    found_motors.append((baud, dxl_id, model_number))
            print("    Legacy scan complete for this baud.")

    # Close port
    portHandler.closePort()
    
    # Summary
    print("\n=======================================================")
    print("SUMMARY")
    print("=======================================================")
    if not found_motors:
        print("No Dynamixels found.")
        print("Troubleshooting:")
        print("1. Check power supply (motors need 11V-12V, not just USB power).")
        print("2. Check the DEVICENAME variable matches your USB dongle.")
        print("3. Try setting PROTOCOL_VERSION = 1.0 if using older AX/MX motors.")
    else:
        for baud, mid, model in found_motors:
            print(f"Baud: {baud} | ID: {mid} | Model: {model}")

if __name__ == '__main__':
    main()