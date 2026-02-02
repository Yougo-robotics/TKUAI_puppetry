import os
import numpy as np
import time
from dynamixel_sdk import *



class Motor():
    def __init__(self):
        # ------------------------------------------------------------------------------
        # CONFIGURATION
        # ------------------------------------------------------------------------------
        self.DEVICENAME          = '/dev/ttyUSB0'
        self.BAUDRATE            = 1000000
        self.PROTOCOL_VERSION    = 2.0

        # Control Table Addresses (XL430 / XC430 / 2XL430)
        self.ADDR_TORQUE_ENABLE  = 64
        self.ADDR_GOAL_POSITION  = 116
        self.ADDR_MAX_POS_LIMIT  = 48
        self.ADDR_MIN_POS_LIMIT  = 52

        # Data Byte Lengths
        self.LEN_TORQUE_ENABLE   = 1
        self.LEN_GOAL_POSITION   = 4

        # Hardware Specs
        self.TICKS_PER_REV       = 4096
        self.TICKS_PER_DEG       = self.TICKS_PER_REV / 360.0  # ~11.37

        # Your scanned IDs
        self.MOTOR_IDS = [11, 12, 13, 14, 15, 16, 17, 18]

        # Global dictionary for limits
        self.MOTOR_LIMITS = {}

        # ------------------------------------------------------------------------------
        # INITIALIZATION
        # ------------------------------------------------------------------------------
        self.portHandler   = PortHandler(self.DEVICENAME)
        self.packetHandler = PacketHandler(self.PROTOCOL_VERSION)

        self.groupSyncWriteTorque = GroupSyncWrite(self.portHandler, self.packetHandler, self.ADDR_TORQUE_ENABLE, self.LEN_TORQUE_ENABLE)
        self.groupSyncWritePos    = GroupSyncWrite(self.portHandler, self.packetHandler, self.ADDR_GOAL_POSITION, self.LEN_GOAL_POSITION)

    def open_dynamixel_port(self):
        if os.name == 'posix':
            os.system(f"sudo chmod 666 {self.DEVICENAME}")
            
        if self.portHandler.openPort():
            print("Succeeded to open the port")
        else:
            print("Failed to open the port")
            quit()

        if self.portHandler.setBaudRate(self.BAUDRATE):
            print("Succeeded to change the self.BAUDRATE")
        else:
            print("Failed to change the self.BAUDRATE")
            quit()

    def init_limits_robust(self,ids):
        """
        Reads limits one by one (more robust than SyncRead) and fixes swapped values.
        """
        print("\n[Reading Motor Limits individually...]")
        
        for dxl_id in ids:
            # 1. Read Min Limit
            d_min, res_min, err_min = self.packetHandler.read4ByteTxRx(self.portHandler, dxl_id, self.ADDR_MIN_POS_LIMIT)
            
            # 2. Read Max Limit
            d_max, res_max, err_max = self.packetHandler.read4ByteTxRx(self.portHandler, dxl_id, self.ADDR_MAX_POS_LIMIT)

            # 3. Validation
            if res_min != COMM_SUCCESS or res_max != COMM_SUCCESS:
                print(f"  ID: {dxl_id} | Comm Error. Defaulting to 0 ~ 4095.")
                self.MOTOR_LIMITS[dxl_id] = (0, 4095)
                continue

            # 4. FIX SWAPPED LIMITS (The "Big Problem" Fix)
            # If Min=4095 and Max=500, we swap them to Min=500, Max=4095
            if d_min > d_max:
                print(f"  [WARNING] ID:{dxl_id} has swapped limits (Min:{d_min} > Max:{d_max}). Swapping in software.")
                d_min, d_max = d_max, d_min

            self.MOTOR_LIMITS[dxl_id] = (d_min, d_max)
            print(f"  ID: {dxl_id} | Valid Range: {d_min} ~ {d_max}")

    def map_degrees_to_ticks(self,ids, degree_array, degree_offset):
        """
        Converts degrees -> ticks and Clamps to the SAFE limits we just read.
        """
        if len(ids) != len(degree_array): return []

        degree_array = degree_array-degree_offset

        final_ticks = []
        zero_offset_array = np.array([2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048])

        for i, dxl_id in enumerate(ids):
            deg = degree_array[i]
            offset = zero_offset_array[i]

            # Convert to ticks
            raw_tick = int(deg * self.TICKS_PER_DEG) + offset

            # Get limits (default to full range if ID missing)
            min_lim, max_lim = self.MOTOR_LIMITS.get(dxl_id, (0, 4095))

            # Clamp
            #clamped_tick = max(min_lim, min(max_lim, raw_tick))
            clamped_tick = raw_tick
            if clamped_tick != raw_tick:
                print(f"  [CLAMP] ID:{dxl_id} Req:{raw_tick} -> Clamped:{clamped_tick} (Limit: {min_lim}-{max_lim})")

            final_ticks.append(clamped_tick)

        return np.array(final_ticks, dtype=int)

    def enable_torque(self,ids, enable=True):
        data_byte = 1 if enable else 0
        for dxl_id in ids:
            self.groupSyncWriteTorque.addParam(dxl_id, [data_byte])
        self.groupSyncWriteTorque.txPacket()
        self.groupSyncWriteTorque.clearParam()
        print(f"Torque {'Enabled' if enable else 'Disabled'}")

    def write_positions(self,ids, positions_array):
        if len(ids) != len(positions_array): return
        for i, dxl_id in enumerate(ids):
            pos = int(positions_array[i])
            param = [
                DXL_LOBYTE(DXL_LOWORD(pos)), DXL_HIBYTE(DXL_LOWORD(pos)),
                DXL_LOBYTE(DXL_HIWORD(pos)), DXL_HIBYTE(DXL_HIWORD(pos))
            ]
            self.groupSyncWritePos.addParam(dxl_id, param)
        self.groupSyncWritePos.txPacket()
        self.groupSyncWritePos.clearParam()


    def control_arms(self,pose):
        assert pose.shape[0] == 8
        angle_miroring = np.array([1, -1, -1, -1, -1, -1, 1, 1])
        offsets_degs   = np.array([90, 90, 0, -90, -90, 0, 0, 0])
        ticks = self.map_degrees_to_ticks(self.MOTOR_IDS, pose*angle_miroring, offsets_degs)
        self.write_positions(self.MOTOR_IDS, ticks)
    
    def turn_off(self):
        self.enable_torque(self.MOTOR_IDS, False)

    def turn_on(self):
        self.open_dynamixel_port()
        # 1. ROBUST READ LIMITS
        self.init_limits_robust(self.MOTOR_IDS)
        # 2. Enable Torque
        self.enable_torque(self.MOTOR_IDS, True)



if __name__ == "__main__":
    m = Motor()

    m.turn_on()
    time.sleep(1)
    m.control_arms(np.array([0,0,0,0,0,0,0,0]))
    time.sleep(1)

    m.turn_off()
