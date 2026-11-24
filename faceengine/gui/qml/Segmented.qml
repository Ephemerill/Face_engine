import QtQuick
import QtQuick.Effects
import "."

Rectangle {
    id: seg
    property var options: []
    property int current: 0
    signal picked(int index)
    implicitHeight: 26
    implicitWidth: options.length * 88
    radius: 7
    color: Theme.segBg

    RectangularShadow {
        anchors.fill: thumb
        radius: thumb.radius
        blur: 3
        offset.y: 0.5
        color: Theme.dark ? "#60000000" : "#30000000"
    }
    Rectangle {
        id: thumb
        y: 2
        height: parent.height - 4
        width: (seg.width - 4) / Math.max(1, seg.options.length)
        x: 2 + seg.current * width
        radius: 6
        color: Theme.segThumb
        Behavior on x { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }
    }
    Row {
        anchors.fill: parent
        anchors.margins: 2
        Repeater {
            model: seg.options
            delegate: Item {
                width: thumb.width
                height: parent.height
                Text {
                    anchors.centerIn: parent
                    text: modelData
                    font.family: Theme.font
                    font.pixelSize: 12
                    font.weight: seg.current === index ? Font.DemiBold : Font.Normal
                    color: Theme.text
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: seg.picked(index)
                }
            }
        }
    }
}
