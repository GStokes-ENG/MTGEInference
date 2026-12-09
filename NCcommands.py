import jax as jnp
import numpy as np
import jax
import jax.numpy as jnp

import matplotlib.pyplot as plt
from scipy.interpolate import BSpline

def commands(tPathType,N):
    
    ##### NOTE: X, Y, Z, B, C = command ####

    print(tPathType)
    if(tPathType == "circular_XYZ"):
        m = int(N / 3)
        
        radius = 100.0
        angle = jnp.linspace(0, 2 * jnp.pi, m, endpoint=False)

        u = -100.0 + radius * jnp.cos(angle)
        v = -100.0 + radius * jnp.sin(angle)
        fixed = jnp.zeros(m)
        B = fixed

        X = u
        Y = v
        Z = -10*jnp.zeros(m)
        commands_XY = jnp.column_stack([X, Y, Z, B, fixed])

        X = u
        Y = fixed
        Z = v
        commands_XZ = jnp.column_stack([X, Y, Z, B, fixed])

        X = fixed
        Y = u
        Z = v
        commands_YZ = jnp.column_stack([X, Y, Z, B, fixed])
        commands_1 = jnp.vstack([commands_XY,commands_YZ,commands_XZ])
    
    if(tPathType == "circularXY_Z"):
        m = int(N/3)
        fixed =jnp.zeros(m)

        B = fixed
        C = fixed
        radius = 50
        angle = jnp.linspace(0, 2 * jnp.pi, m, endpoint=False)

        u = -100.0 + radius * jnp.cos(angle)
        v = -100.0 + radius * jnp.sin(angle)

        X = u
        Y = v
        Z = -400*jnp.ones(m)
        commands_XY = jnp.column_stack([X, Y, Z, B, C])

        radius = 70
        u = -100.0 + radius * jnp.cos(angle)
        v = -100.0 + radius * jnp.sin(angle)

        X = u
        Y = v
        Z =-405*jnp.ones(m)
        commands_XZ = jnp.column_stack([X, Y, Z, B, C])


        radius = 100
        u = -100.0 + radius * jnp.cos(angle)
        v = -100.0 + radius * jnp.sin(angle)

        X = u
        Y = v
        Z =-410*jnp.ones(m)
        commands_YZ = jnp.column_stack([X, Y, Z, B, C])
        commands_1 = jnp.vstack([commands_XY,commands_YZ,commands_XZ])

    elif(tPathType =="circular_XY_ZY"):
        m = int(N/2)

        radius = 100.0
        angle = jnp.linspace(0, 2 * jnp.pi, m, endpoint=False)

        u = -100.0 + radius * jnp.cos(angle)
        v = -100.0 + radius * jnp.sin(angle)
        fixed = jnp.zeros(m)
        B = -jnp.pi/10*jnp.ones(m)

        X = u
        Y = v
        Z = fixed
        commands_XY = jnp.column_stack([X, Y, Z, fixed, fixed])

        u_V = -100.0 + radius * jnp.cos(angle/2)
        v_V = -100.0 + radius * jnp.sin(angle/2)
        X = fixed
        Y = u_V
        Z = v_V
        commands_XZ = jnp.column_stack([X, Y, Z, fixed, fixed])
        
        commands_1 = jnp.vstack([commands_XY,commands_XZ])

    elif(tPathType == "linearXYZBC"):
        m = N
        # X = 0 * jnp.ones(m)
        # Y = 0 * jnp.ones(m)
        # Z = jnp.linspace(0, -200, m)
        # commands_Z = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])

        X = jnp.linspace(0, -300, m)
        Y = 0 * jnp.ones(m)
        Z = 0 * jnp.ones(m)
        commands_X = jnp.column_stack([X, Y, Z,jnp.linspace(0, -jnp.pi/6, m),jnp.linspace(0, -jnp.pi/6, m)])

        # X = 0 * jnp.ones(m)
        # Y = jnp.linspace(0, -200, m)
        # Z = 0 * jnp.ones(m)
        # C = jnp.linspace(0, -jnp.pi/6, m)

        # commands_Y = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])

        commands_1 = jnp.vstack([commands_X])

    elif(tPathType == "linearXYZ_o"):
        m = int(N/3)
        X = 0 * jnp.ones(m)
        Y = 0 * jnp.ones(m)
        Z = jnp.linspace(0, -200, m)
        commands_Z = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        X = jnp.linspace(0, -200, m)
        Y = 0 * jnp.ones(m)
        Z = 0 * jnp.ones(m)
        commands_X = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(0, -200, m)
        Z = 0 * jnp.ones(m)
        commands_Y = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        commands_1 = jnp.vstack([commands_X,commands_Y,commands_Z])
    
    elif(tPathType == "linearXYZ_line"):
        m = int(N/3)
        X = jnp.linspace(0, -200, m)
        Y = jnp.linspace(0, -200, m)
        Z = jnp.linspace(0, -200, m)
        commands_1 = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])

        commands_1 = jnp.vstack([commands_1])

    elif(tPathType == "linearXYZ_ROT"):
        m = N
        C = [0, jnp.pi / 2, jnp.pi, 3 * jnp.pi / 2]
        B = [-35 * jnp.pi/180,0,35 * jnp.pi/180]
        zeros = jnp.zeros(m)
        origin = -100 * jnp.ones(m)

        paths = []
    
        for angle in B:
            B_values = jnp.full(m, angle)
            C_values = zeros

            # X line: (-100, 0, 0) → (-300, 0, 0)
            commands_X = jnp.column_stack([
                jnp.linspace(-100, -300, m),
                zeros,
                zeros,
                B_values,
                C_values,
            ])

            # Y line: (-100, 0, 0) → (-100, -200, 0)
            commands_Y = jnp.column_stack([
                origin,
                jnp.linspace(0, -200, m),
                zeros,
                B_values,
                C_values,
            ])

            # Z line: (-100, 0, 0) → (-100, 0, -200)
            commands_Z = jnp.column_stack([
                origin,
                zeros,
                jnp.linspace(0, -200, m),
                B_values,
                C_values,
            ])

            paths.extend([commands_X, commands_Y, commands_Z])

        # Separate cuts: shape (12, N, 5)
        commands_paths = jnp.stack(paths)

        # Combined commands: shape (12*N, 5)
        commands_1 = commands_paths.reshape(-1, 5)

    elif(tPathType=="splineXYZ"):
        m = N
        control_points = np.array([[0, 0, 0], [-10, -30,-10], [-40, -40, -20], [-60, -200, -100], [-100, -200, -50],[-140, -100, -40],[-200, -50, -20]])
        x, y, z = control_points[:, 0], control_points[:, 1], control_points[:, 2]

        degree = 4  # Degree of the B-spline
        n_control_points = len(control_points)

        # Uniform knot vector with clamping at the ends (length = n_control_points + degree + 1)
        knots = np.concatenate((
            np.zeros(degree), 
            np.linspace(0, 1, n_control_points - degree + 1), 
            np.ones(degree)
        ))

        t_values = np.linspace(0, 1, m)
        spline_x = BSpline(knots, x, degree)
        spline_y = BSpline(knots, y, degree)
        spline_z = BSpline(knots, z, degree)

        cmd_x = spline_x(t_values)
        cmd_y = spline_y(t_values)
        cmd_z = spline_z(t_values)

        commands_p3 = jnp.column_stack([cmd_x, cmd_y, cmd_z, 0*jnp.ones(m), 0*jnp.ones(m)])  
        commands_1 = jnp.vstack([commands_p3])

        # fig = plt.figure(figsize=(10, 8))
        # ax = fig.add_subplot(projection='3d')

        # ax.plot(x, y, z, 'ro--', label="Control Points")  # Control polygon
        # ax.plot(cmd_x, cmd_y, cmd_z, 'b-', linewidth=2, label="B-Spline Curve")  # B-spline curve

        # # Add labels using the correct 3D methods
        # ax.set_xlabel("X-axis")
        # ax.set_ylabel("Y-axis")
        # ax.set_zlabel("Z-axis")
        # ax.set_title("3D B-Spline Curve from Control Points")

        # ax.legend()
        # ax.grid(True)
        # plt.show()

    elif(tPathType=="splineXY"):
        m = N
        control_points = np.array([[0, 0], [-60, -100], [-100, -40], [-140, -30], [-200, -130]])
        x, y = control_points[:, 0], control_points[:, 1]

        degree = 3  # Degree of the B-spline
        n_control_points = len(control_points)

        # Uniform knot vector with clamping at the ends (length = n_control_points + degree + 1)
        knots = np.concatenate((
            np.zeros(degree), 
            np.linspace(0, 1, n_control_points - degree + 1), 
            np.ones(degree)
        ))

        t_values = np.linspace(0, 1, m)  
        spline_x = BSpline(knots, x, degree)
        spline_y = BSpline(knots, y, degree)

        cmd_x = spline_x(t_values)
        cmd_y = spline_y(t_values)

        commands_p3 = jnp.column_stack([cmd_x, cmd_y, 0*jnp.ones(m), 0*jnp.ones(m), 0*jnp.ones(m)])  

        commands_1 = jnp.vstack([commands_p3])

        plt.plot(x, y, 'ro--', label="Control Points")  # Control polygon
        plt.plot(cmd_x, cmd_y, 'b-', label="B-Spline Curve")  # B-spline curve
        plt.legend()
        plt.xlabel("X-axis")
        plt.ylabel("Y-axis")
        plt.title("B-Spline Curve from Control Points")
        plt.grid()
        plt.show()

    elif(tPathType=="splineXZ"):
        m = N
        control_points = np.array([[0, 0], [-60, -100], [-100, -40], [-140, -30], [-200, -130]])
        x, z = control_points[:, 0], control_points[:, 1]

        degree = 3  # Degree of the B-spline
        n_control_points = len(control_points)

        # Uniform knot vector with clamping at the ends (length = n_control_points + degree + 1)
        knots = np.concatenate((
            np.zeros(degree), 
            np.linspace(0, 1, n_control_points - degree + 1), 
            np.ones(degree)
        ))

        t_values = np.linspace(0, 1, m)  
        spline_x = BSpline(knots, x, degree)
        spline_z = BSpline(knots, z, degree)

        cmd_x = spline_x(t_values)
        cmd_z = spline_z(t_values)
                

        commands_p3 = jnp.column_stack([cmd_x,0*jnp.ones(m),cmd_z , 0*jnp.ones(m), 0*jnp.ones(m)])  

        commands_1 = jnp.vstack([commands_p3])

        plt.plot(x, z, 'ro--', label="Control Points")  # Control polygon
        plt.plot(cmd_x, cmd_z, 'b-', label="B-Spline Curve")  # B-spline curve
        plt.legend()
        plt.xlabel("X-axis")
        plt.ylabel("Y-axis")
        plt.title("B-Spline Curve from Control Points")
        plt.grid()
        plt.show()


    elif(tPathType == "linearX"):
        m = N
        X = jnp.linspace(-500, -600, m)
        Y = 0 * jnp.ones(m)
        Z = 0 * jnp.ones(m)
        #commands_X = jnp.column_stack([X, Y, Z,0*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])
        #commands_X1 = jnp.column_stack([X, Y, Z,(jnp.pi/2)*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])
        commands_X2= jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])


        commands_1 = jnp.vstack([commands_X2])

    elif(tPathType == "linearY"):
        m = N
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(0, -100, m)
        Z = 0 * jnp.ones(m)
        commands_Y = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])

        commands_1 = jnp.vstack([commands_Y])

    elif(tPathType == "linearZ"):
        m = N
        X = 0 * jnp.ones(m)
        Y = 0 * jnp.ones(m)
        Z = jnp.linspace(0, -200, m)
        commands_Z = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])

        commands_1 = jnp.vstack([commands_Z])

    elif(tPathType == "linearYZ"):
        m = N
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_1 = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_2 = jnp.column_stack([X, Y, Z,jnp.pi/4*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])

        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_2 = jnp.column_stack([X, Y, Z,jnp.pi/2*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])
        commands_1 = jnp.vstack([commands_YZ_1,commands_YZ_2])
    
    elif(tPathType == "linearXY"):
        m = int(N/3)
        X = jnp.linspace(0, -200, m)
        Y = jnp.linspace(0, -200, m)
        Z = 0 * jnp.ones(m)
        commands_XY = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        commands_1 = jnp.vstack([commands_XY])


    elif(tPathType == "linearXZ_"):
        m = N
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_1 = jnp.column_stack([X, Y, Z,0*jnp.ones(m),0*jnp.ones(m)])
        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_2 = jnp.column_stack([X, Y, Z,jnp.pi/4*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])

        X = 0 * jnp.ones(m)
        Y = jnp.linspace(-150, -200, m)
        Z = jnp.linspace(-150, -200, m)
        commands_YZ_2 = jnp.column_stack([X, Y, Z,jnp.pi/2*jnp.ones(m),(jnp.pi/2)*jnp.ones(m)])
        commands_1 = jnp.vstack([commands_YZ_1,commands_YZ_2])

        #JAVAD EXPERIMENT
    # elif(tPathType == "pyramid"):
    #     m = N  # Measurement points per side
    #     fraction = (jnp.arange(m) + 0.5) / m
    #     commands_steps = []

    #     for level in range(1, 3):
    #         depth = -100 * level
    #         inset = 5.0 * (5 - level)

    #         low = -200.0 + inset
    #         high = -inset

    #         forward = low + fraction * (high - low)
    #         reverse = forward[::-1]
    #         lower = jnp.full_like(forward, low)
    #         upper = jnp.full_like(forward, high)
    #         Z = jnp.full_like(forward, depth)
    #         B = jnp.zeros_like(forward)
    #         C = jnp.zeros_like(forward)

    #         side_1 = jnp.column_stack([forward, lower, Z, B, C])
    #         side_2 = jnp.column_stack([upper, forward, Z, B, C])
    #         side_3 = jnp.column_stack([reverse, upper, Z, B, C])
    #         side_4 = jnp.column_stack([lower, reverse, Z, B, C])

    #         commands_steps.append(jnp.vstack([side_1, side_2, side_3, side_4]))

    #     # Repeat the first contour at B = 90°.
    #     depth = -5.0
    #     inset = 20.0

    #     low = -200.0 + inset
    #     high = -inset

    #     forward = low + fraction * (high - low)
    #     reverse = forward[::-1]
    #     lower = jnp.full_like(forward, low)
    #     upper = jnp.full_like(forward, high)
    #     Z = jnp.full_like(forward, depth)
    #     B = jnp.full_like(forward, jnp.pi / 2)

    #     sides = [
    #         (forward, lower),
    #         (upper, forward),
    #         (reverse, upper),
    #         (lower, reverse),
    #     ]

    #     for side_index, (X, Y) in enumerate(sides):
    #         C = jnp.full_like(forward, side_index * jnp.pi / 2)
    #         commands_steps.append(jnp.column_stack([X, Y, Z, B, C]))

    #     commands_1 = jnp.vstack(commands_steps)  # (20 * N, 5)
    #     # print(commands_1)
    elif tPathType == "pyramid":
        m = N  # Measurements per side
        fraction = (jnp.arange(m) + 0.5) / m
        commands_steps = []

        # Two top contours at B = C = 0.
        for level in range(1, 3):
            depth = -50.0 * level
            inset = 5.0 * (5 - level)

            low = -200.0 + inset
            high = -inset

            forward = low + fraction * (high - low)
            reverse = forward[::-1]
            lower = jnp.full_like(forward, low)
            upper = jnp.full_like(forward, high)
            Z = jnp.full_like(forward, depth)
            B = jnp.full_like(forward, jnp.pi / 2)  # B = 90° at every pose
            C = jnp.full_like(forward,-jnp.pi / 2)

            side_1 = jnp.column_stack([forward, lower, Z, B, C])
            side_2 = jnp.column_stack([upper, forward, Z, B, C])
            side_3 = jnp.column_stack([reverse, upper, Z, B, C])
            side_4 = jnp.column_stack([lower, reverse, Z, B, C])

            commands_steps.append(jnp.vstack([side_1, side_2,side_3,side_4]))

            #One square contour at each C index, all at Z = -5 mm.
            low, high = -200.0, 0.0

            forward = low + fraction * (high - low)
            reverse = forward[::-1]
            lower = jnp.full_like(forward, low)
            upper = jnp.full_like(forward, high)
            Z = jnp.full_like(forward, -5.0)
            B = jnp.full_like(forward, jnp.pi / 2)

            for c_index in range(4):
                C = jnp.zeros_like(forward)
                side_1 = jnp.column_stack([forward, lower, Z, B, C])
                side_2 = jnp.column_stack([upper, forward, Z, B, C])
                side_3 = jnp.column_stack([reverse, upper, Z, B, C])
                side_4 = jnp.column_stack([lower, reverse, Z, B, C])

                commands_steps.append(jnp.vstack([side_1, side_2]))

        commands_1 = jnp.vstack(commands_steps)  # (20 * N, 5)

    elif tPathType == "pyramidsimple":
            fraction = (jnp.arange(N) + 0.5) / N
            commands_steps = []

            # One X pass and one Y pass at each depth, with B = C = 0°.
            for level in range(1, 5):
                depth = -10.0 * level
                outset = 10.0 * (level - 1)

                low = -50.0 - outset
                high = 0.0
                forward = low + fraction * (high - low)

                lower = jnp.full_like(forward, low)
                upper = jnp.full_like(forward, high)
                Z = jnp.full_like(forward, depth)
                B = jnp.zeros_like(forward)
                C = jnp.zeros_like(forward)

                if(level == 1 or level == 4):
                    pass_Y = jnp.column_stack([upper, forward, Z, B, C])
                    pass_X = jnp.column_stack([forward, lower, Z, B, C])
                    commands_steps.extend([pass_X, pass_Y])

            # One tilted Y pass at Z = -5 mm, B = 90°, C = 0°.
            Y = -100.0 + 100.0 * fraction
            X = jnp.full_like(Y, -20.0)
            Z = jnp.full_like(Y, -5.0)
            B = jnp.full_like(Y, jnp.pi / 2)
            C = jnp.zeros_like(Y)
            commands_steps.append(jnp.column_stack([X, Y, Z, B, C]))

            #################### COMMENT OUT IF NOT WORKING ###################
            # Optional tilted X pass: from (X, Y) = (-20, 0) to (-220, 0).
            X_line = -20.0 - 100.0 * fraction
            Y_line = jnp.zeros_like(X_line)
            commands_steps.append(jnp.column_stack([X_line, Y_line, Z, B, C]))
            ##################################

            commands_1 = jnp.vstack(commands_steps)


    elif tPathType == "fiveAxis":
        t = jnp.linspace(0.0, 2.0 * jnp.pi, N)

        # Elliptical XY path with varying machine Z, in mm.
        X = -150.0 + 80.0 * jnp.cos(t)
        Y = -120.0 + 60.0 * jnp.sin(t)
        Z = -150.0 + 40.0 * jnp.sin(2.0 * t + jnp.pi / 4)

        # Tilt B from 0° to 90° and back while C makes one revolution.
        B = (jnp.pi / 4) * (1.0 - jnp.cos(t))
        C = t - jnp.pi

        commands_1 = jnp.column_stack([X, Y, Z, B, C])  # (N, 5)


    # elif tPathType == "pyramidsimple_ubc":

    #     center = -40.0
    #     passes = []

    #     for width, depth in ((60.0, -410.0), (80.0, -440.0)):
    #         low = center - width / 2
    #         high = center + width / 2
    #         travel = jnp.linspace(low, high, N)

    #         z = jnp.full_like(travel, depth)
    #         zero = jnp.zeros_like(travel)

    #         y_pass = jnp.column_stack([
    #             jnp.full_like(travel, high), travel, z, zero, zero
    #         ])
    #         x_pass = jnp.column_stack([
    #             travel, jnp.full_like(travel, low), z, zero, zero
    #         ])
    #         passes.extend([y_pass, x_pass])

    #     # Mirror the top L across X = -40 and set B to 90 degrees.
    #     for top_pass in passes[:2]:
    #         mirrored = top_pass.at[:, 0].set(2 * center - top_pass[:, 0])
    #         mirrored = top_pass.at[:, 2].set(-440+5)
    #         mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
    #         # mirrored = mirrored.at[:, 4].set(jnp.pi / 2)
    #         passes.append(mirrored)

    #     commands_1 = jnp.vstack(passes)
    elif tPathType == "pyramidsimple2":
        cx, cy = -50.0, -50.0
        top_z = -310.0

        top_width = 50.0
        lower_width = 150.0
        step_down = 50.0
        rotated_width = 80.0
        rotated_b_deg = 90.0

        fraction = (jnp.arange(N) + 0.5) / N
        commands_steps = []

        for width, z, b_deg in (
            (top_width, top_z, 0.0),
            (lower_width, top_z - step_down, 0.0),
            (rotated_width, top_z, rotated_b_deg),
        ):
            half = width / 2.0
            offset = width * (fraction - 0.5)

            Z = jnp.full_like(offset, z)
            C = jnp.zeros_like(offset)
            B = jnp.full_like(offset, jnp.deg2rad(b_deg))

            front = jnp.column_stack([
                cx + offset, jnp.full_like(offset, cy - half), Z, B, C
            ])
            right = jnp.column_stack([
                jnp.full_like(offset, cx + half), cy + offset, Z, B, C
            ])
            commands_steps.extend([front, right])

        commands_1 = jnp.vstack(commands_steps)


    elif tPathType == "pyramidsimple3":
            cx, cy = -100.0, -100.0
            top_z = -310.0
    
            top_width = 50.0
            lower_width = 150.0
            step_down = 50.0
            rotated_width = 80.0
            rotated_b_deg = 90.0
    
            fraction = (jnp.arange(N) + 0.5) / N
            commands_steps = []

            depth_of_cut = 10.0  # mm. Replace with your actual depth of cut.

            for width, z, c_deg, x_shift in (
                (top_width, top_z, 0.0, 0.0),
                (lower_width, top_z - step_down, 0.0, 0.0),
                (rotated_width, top_z, rotated_b_deg, -depth_of_cut),
            ):
                pass_cx = cx + x_shift
                half = width / 2.0
                offset = width * (fraction - 0.5)

                Z = jnp.full_like(offset, z)
                B = jnp.zeros_like(offset)
                C = jnp.full_like(offset, jnp.deg2rad(c_deg))

                front = jnp.column_stack([
                    pass_cx + offset, jnp.full_like(offset, cy - half), Z, B, C
                ])
                right = jnp.column_stack([
                    jnp.full_like(offset, pass_cx + half), cy + offset, Z, B, C
                ])
                commands_steps.extend([front, right])
                commands_1 = jnp.vstack(commands_steps)


################# USEFUL PATHS ###############################
    elif tPathType == "pyramidsimple_ubc":
            center_x, center_y = -100.0, -100.0
            rotated_center_x, rotated_center_y = -40.0, -40.0
            rotated_z = -435.0
    
            passes = []
    
            for width, depth in ((60.0, -380.0), (80.0, -440.0)):
                half = width / 2.0
                travel = jnp.linspace(-half, half, N)
    
                z = jnp.full_like(travel, depth)
                zero = jnp.zeros_like(travel)
    
                y_pass = jnp.column_stack([
                    jnp.full_like(travel, center_x + half),
                    center_y + travel,
                    z, zero, zero,
                ])
                x_pass = jnp.column_stack([
                    center_x + travel,
                    jnp.full_like(travel, center_y - half),
                    z, zero, zero,
                ])
                passes.extend([y_pass, x_pass])
    
            rotated_center_x = center_x + (59.0+10)
            rotated_center_y = center_y
    
            for top_pass in passes[:2]:
                mirrored = top_pass.at[:, 0].set(
                    rotated_center_x - (top_pass[:, 0] - center_x)
                )
                mirrored = mirrored.at[:, 1].add(rotated_center_y - center_y)
                mirrored = mirrored.at[:, 2].set(rotated_z)
                mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
                passes.append(mirrored)

            for top_pass in passes[:2]:
                mirrored = top_pass.at[:, 0].set(
                    rotated_center_x - (top_pass[:, 0] - center_x)
                )
                mirrored = mirrored.at[:, 1].add(rotated_center_y - center_y)
                mirrored = mirrored.at[:, 2].set(rotated_z)
                mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
                mirrored = mirrored.at[:, 4].set(jnp.pi / 2)

                passes.append(mirrored)
    
            commands_1 = jnp.vstack(passes)
            
    
    elif tPathType == "pyramidcomp_ubc":
        center_x, center_y = -100.0, -100.0             #-> remove duplicate corners!
        rotated_center_x = center_x + 70.0
        rotated_center_y = center_y
        rotated_z = -435.0

        passes = []
        #passes_side = []

        #for width, depth in ((60.0, -220.0), (180.0, -440.0)):
        for width, depth in ((60.0, -420.0), (80.0, -440.0)):
            half = width / 2.0
            travel = jnp.linspace(-half, half, N)

            z = jnp.full_like(travel, depth)
            zero = jnp.zeros_like(travel)
            left = jnp.full_like(travel, center_x - half)
            right = jnp.full_like(travel, center_x + half)
            bottom = jnp.full_like(travel, center_y - half)
            top = jnp.full_like(travel, center_y + half)

            y_pass = jnp.column_stack([right, center_y + travel, z, zero, zero])
            top_pass = jnp.column_stack([center_x + travel[::-1], top, z, zero, zero])
            left_pass = jnp.column_stack([left, center_y + travel[::-1], z, zero, zero])
            x_pass = jnp.column_stack([center_x + travel, bottom, z, zero, zero])

            passes.extend([y_pass, top_pass, left_pass, x_pass])
        ##Mirror only the right and bottom edges of the upper square.
        for edge in (passes[0], passes[3]):
            mirrored = edge.at[:, 0].set(rotated_center_x - (edge[:, 0] - center_x))
            mirrored = mirrored.at[:, 1].add(rotated_center_y - center_y)
            mirrored = mirrored.at[:, 2].set(rotated_z)
            mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
            passes.append(mirrored)

        for edge in (passes[0], passes[3]):
            mirrored = edge.at[:, 0].set(rotated_center_x - (edge[:, 0] - center_x))
            mirrored = mirrored.at[:, 1].add(rotated_center_y - center_y)
            mirrored = mirrored.at[:, 2].set(rotated_z)
            mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
            mirrored = mirrored.at[:, 4].set(jnp.pi / 2)
            passes.append(mirrored)

        # for edge in (passes[0], passes[3]):
        #     mirrored = edge.at[:, 0].set(rotated_center_x - (edge[:, 0] - center_x))
        #     #mirrored = mirrored.at[:, 1].add(rotated_center_y - center_y)
        #     mirrored = mirrored.at[:, 2].set(rotated_z)
        #     mirrored = mirrored.at[:, 3].set(jnp.pi / 2)
        #     mirrored = mirrored.at[:, 4].set(jnp.pi + jnp.pi / 2)
        #     passes.append(mirrored)

        redundant_idx = jnp.array([N-1,
        2*N-1,3*N-1,4*N-1,5*N-1,6*N-1,7*N-1,8*N-1])
        commands_1 = jnp.vstack(passes)

        commands_1 = jnp.delete(commands_1, 
                                redundant_idx, 
                                axis=0)
        # print(commands_1.shape)

    # ############## FINAL PATH ###########
    # elif tPathType == "pyramidcomp_ubc_FINAL":
    #         passes = []
    #         xc, yc = -100.0, -100.0             #-> remove duplicate corners!
    #         exc = 1.5                           #excess on length (helps remove corners)
    #         l_t = 59+(2*exc)                   #length of top
    #         l_b = 74+(2*exc)

    #         vx_1,vy_1 = xc +(l_t/2),yc+(l_t/2)
    #         vx_2,vy_2 = xc +(l_t/2),yc-(l_t/2)
    #         vx_3,vy_3 = xc -(l_t/2),yc-(l_t/2)
    #         vx_4,vy_4 = xc -(l_t/2),xc+(l_t/2)

    #         jnp.linspace(vx_1)

    #         commands_1 = jnp.vstack(passes)    


#jnp.linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0, device=None)

    return commands_1, len(commands_1)

